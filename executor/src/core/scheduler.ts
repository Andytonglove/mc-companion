/**
 * Single-body task scheduler (spec sections 4.1, 5.1).
 *
 * Invariants implemented here:
 *  - exactly one body owner; the ownership token increments whenever a new owner
 *    takes the body (after idle, or after a confirmed handover);
 *  - exactly one terminal result per accepted task, written through
 *    `emitTerminal`; late `run`/`cancel` resolutions and native operations that
 *    settle afterwards can never rewrite it;
 *  - a stop is only "done" when the skill `run` settled, the skill `cancel`
 *    settled, every tracked native operation of that owner token reached zero,
 *    and the plugin idleness check passes — all inside `cleanupMs`;
 *  - a stop that cannot be confirmed within `cleanupMs` is STOP_TIMEOUT:
 *    current task `timeout` + `effectState: 'unknown'`, queued tasks
 *    `unavailable` + known, scheduler enters `fault`;
 *  - priority is assigned by the controller, never raised by callers.
 */
import type { Bot } from 'mineflayer';
import type {
  ActiveTaskView,
  CancelOutcome,
  CancelRequest,
  EffectState,
  EventPage,
  FaultInfo,
  Observation,
  OwnershipView,
  PlanStatus,
  Priority,
  SchedulerPort,
  SchedulerState,
  SchedulerStateName,
  SkillContext,
  SkillDefinition,
  SkillRunResult,
  SubmitOutcome,
  TaskEvent,
  TaskOrigin,
  TaskResult,
  TaskStatus,
  TaskSubmission,
  TelemetrySink,
} from './types.js';
import { PRIORITY, StopTimeoutError, isPlanStatus } from './types.js';
import { TaskLedger, DEFAULT_RESULT_TTL_MS } from './ledger.js';
import { Metrics } from './metrics.js';
import { compileParams } from '../skills/params.js';
import type { NvnPolicyPort } from '../rl/nvnPolicyCombat.js';

export const DEFAULT_CLEANUP_MS = 200;
export const MAX_EVENTS = 10_000;
export const DEFAULT_EVENT_PAGE = 200;
export const MAX_EVENT_PAGE = 1_000;
export const MAX_SUBMISSION_TIMEOUT_MS = 3_600_000;

export interface SchedulerDeps {
  bot: Bot;
  hostPlayer: string;
  observation: () => Observation;
  telemetry?: TelemetrySink;
  log?: (message: string, extra?: Record<string, unknown>) => void;
  /** Monotonic milliseconds. */
  now?: () => number;
  ledger?: TaskLedger;
  cleanupMs?: number;
  idleCheck?: () => boolean | Promise<boolean>;
  /** Optional diagnostic reporter for which plugin(s) currently hold the body. */
  busyReasons?: () => string[];
  /**
   * Optional safe quiesce hook invoked ONLY when the scheduler has verified zero
   * active tasks, zero pending runs, zero tracked native ops, and zero stop
   * waiters, yet plugins still report stale/leaked non-idle state.
   */
  quiescePlugins?: () => void;
  skillLookup?: (id: string) => SkillDefinition<any> | undefined;
  nvnCombat?: NvnPolicyPort | null;
  /** Optional initial session id (defaults to 's-1' for deterministic tests; live process passes a unique boot id). */
  initialSessionId?: string;
}

type StopStatus = 'cancelled' | 'preempted' | 'timeout';

interface StopOptions {
  statusOnSuccess: StopStatus;
  reason: string;
  cancelReason?: string;
}

interface PreparedTask {
  task: TaskSubmission;
  skill: SkillDefinition<any>;
  params: Record<string, unknown>;
  priority: Priority;
  origin: TaskOrigin;
  seq: number;
}

interface RunningTask {
  task: TaskSubmission;
  skill: SkillDefinition<any>;
  params: Record<string, unknown>;
  priority: Priority;
  origin: TaskOrigin;
  seq: number;
  token: number;
  startedAt: number;
  controller: AbortController;
  ctx: SkillContext;
  runPromise: Promise<SkillRunResult>;
  runSettled: boolean;
  settledResult?: SkillRunResult;
  cancelPromise: Promise<void>;
  stopStarted: boolean;
  stopPromise: Promise<void> | null;
  finished: boolean;
  watchdog?: ReturnType<typeof setTimeout>;
  timeoutMs: number;
  cleanupMs: number;
  cancelError?: string;
}

interface TerminalArgs {
  taskId: string;
  skillId: string;
  planId?: string;
  stepIndex?: number;
  status: TaskStatus;
  effectState: EffectState;
  durationMs: number;
  reason?: string;
  cancelReason?: string;
  metrics?: Record<string, number>;
  data?: Record<string, unknown>;
  retrySafe?: boolean;
}

const PRIORITY_VALUES: readonly number[] = [0, 1, 2, 3, 4];
const ORIGINS: readonly TaskOrigin[] = ['player', 'plan', 'arbiter', 'reflex', 'rl', 'proactive'];

function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Delay that never keeps the process alive on its own. */
function delayUnref(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    timer.unref?.();
  });
}

/**
 * Priority enforcement. The controller assigns priority, but a caller must not
 * be able to raise it:
 *  - origin `plan` is always clamped to Plan(3), whatever it asked for;
 *  - `reflex` may only use 0, `player` 1, `arbiter` 2, `rl` 3 (Plan level);
 *  - any other combination is rejected.
 */
function enforcedPriority(
  submission: TaskSubmission,
  allowPlanPriority: boolean,
): { ok: true; priority: Priority } | { ok: false; reason: string } {
  const origin = submission.origin;
  if (!ORIGINS.includes(origin)) {
    return { ok: false, reason: `unknown task origin ${String(origin)}` };
  }
  const priority = submission.priority;
  if (typeof priority !== 'number' || !PRIORITY_VALUES.includes(priority)) {
    return { ok: false, reason: `invalid priority ${String(priority)}` };
  }
  if (origin === 'plan') {
    // Public submissions are never trusted to raise a plan above Plan level.
    // Validated command-bound plan steps may run at Player level (1); they use
    // the internal `submitPlanStep` path.
    if (allowPlanPriority && (priority === PRIORITY.Player || priority === PRIORITY.Plan)) {
      return { ok: true, priority };
    }
    return { ok: true, priority: PRIORITY.Plan };
  }
  if (origin === 'reflex') {
    if (priority === PRIORITY.Reflex) return { ok: true, priority: PRIORITY.Reflex };
    return { ok: false, reason: `reflex origin must use priority 0 (got ${priority})` };
  }
  if (origin === 'player') {
    if (priority === PRIORITY.Player) return { ok: true, priority: PRIORITY.Player };
    return { ok: false, reason: `player origin must use priority 1 (got ${priority})` };
  }
  if (origin === 'arbiter') {
    if (priority === PRIORITY.Arbiter) return { ok: true, priority: PRIORITY.Arbiter };
    return { ok: false, reason: `arbiter origin must use priority 2 (got ${priority})` };
  }
  if (origin === 'rl') {
    if (priority === PRIORITY.Plan) return { ok: true, priority: PRIORITY.Plan };
    return { ok: false, reason: `rl origin must use priority 3 (got ${priority})` };
  }
  if (origin === 'proactive') {
    if (priority === PRIORITY.Proactive) return { ok: true, priority: PRIORITY.Proactive };
    return { ok: false, reason: `proactive origin must use priority 4 (got ${priority})` };
  }
  return { ok: false, reason: `unsupported origin ${String(origin)}` };
}

export class TaskScheduler implements SchedulerPort {
  private readonly deps: SchedulerDeps;
  private readonly now: () => number;
  private readonly ledger: TaskLedger;
  /** Read-only result ledger, exposed for `/tasks/:id` (200/410/404) semantics. */
  readonly results: TaskLedger;
  private readonly metrics = new Metrics();
  private readonly defaultCleanupMs: number;
  private readonly shared = new Map<string, unknown>();

  /** Live ownership token; incremented whenever a new owner takes the body. */
  private ownerToken = 0;
  readonly ownership: OwnershipView;

  private sessionCounter = 1;
  private session = 's-1';
  private intentRev = 0;

  private stateName: SchedulerStateName = 'idle';
  private faults: FaultInfo[] = [];
  private current: RunningTask | null = null;
  private queue: PreparedTask[] = [];
  private seqCounter = 0;

  /** Identity state for task ids: reserved by a plan, queued, running, terminal. */
  private readonly taskIds = new Map<string, 'reserved' | 'queued' | 'running' | 'terminal'>();
  /** Tracked native operations per owner token. */
  private readonly opsByToken = new Map<number, number>();
  /** Raw skill `run` promises that have not settled yet (blocks clearFault). */
  private readonly inFlightRuns = new Set<Promise<SkillRunResult>>();
  /** Stop-adapter promises (skill cancel + stop wait) currently in progress. */
  private readonly stopWaiters = new Set<Promise<void>>();

  private readonly taskEndListeners = new Set<(result: TaskResult) => void>();
  private readonly planEndListeners = new Set<(planId: string, status: PlanStatus) => void>();

  private readonly events: TaskEvent[] = [];
  private eventCursor = 0;
  private eventGapFloor = 0;

  private idleCache = false;
  private idleRefreshInFlight = false;
  private pumping = false;

  constructor(deps: SchedulerDeps) {
    this.deps = deps;
    if (typeof deps.initialSessionId === 'string' && deps.initialSessionId.trim().length > 0) {
      this.session = deps.initialSessionId.trim();
    }
    this.now = deps.now ?? Date.now;
    this.defaultCleanupMs =
      Number.isInteger(deps.cleanupMs) && (deps.cleanupMs as number) > 0 ? (deps.cleanupMs as number) : DEFAULT_CLEANUP_MS;
    this.ledger =
      deps.ledger ?? new TaskLedger({ capacity: 10_000, resultTtlMs: DEFAULT_RESULT_TTL_MS, now: this.now });
    this.results = this.ledger;
    this.ownership = {
      current: () => this.ownerToken,
      holds: (token: number) => token === this.ownerToken,
    };
    for (const name of [
      'submitted',
      'rejected',
      'succeeded',
      'failed',
      'cancelled',
      'preempted',
      'timeouts',
      'stopTimeouts',
      'queued',
      'unavailable',
      'faults',
      'faultsCleared',
    ]) {
      this.metrics.increment(name, 0);
    }
    this.refreshIdle();
  }

  // -------------------------------------------------------------------------
  // Public port surface
  // -------------------------------------------------------------------------

  submit(submission: TaskSubmission): SubmitOutcome {
    return this.runSubmit(submission, false);
  }

  /**
   * Internal submission path for plan steps already validated by PlanExecutor.
   * A command-bound plan was granted Player priority (1) by the controller, so
   * this path accepts plan origin at priority 1 or 3 only; everything else
   * (identity, fault, preconditions, params) is validated exactly like `submit`.
   */
  submitPlanStep(submission: TaskSubmission): SubmitOutcome {
    return this.runSubmit(submission, true);
  }

  private runSubmit(submission: TaskSubmission, allowPlanPriority: boolean): SubmitOutcome {
    let outcome: SubmitOutcome;
    try {
      outcome = this.submitInner(submission, allowPlanPriority);
    } catch (err) {
      const message = `scheduler submit error: ${errorMessage(err)}`;
      this.log(message, { taskId: (submission as TaskSubmission | undefined)?.taskId });
      outcome = { accepted: false, status: 'failed', reasons: [message] };
    }
    if (!outcome.accepted) this.metrics.increment('rejected');
    return outcome;
  }

  cancel(request: CancelRequest): CancelOutcome {
    const reason =
      typeof request?.reason === 'string' && request.reason.trim().length > 0 ? request.reason.trim() : 'cancelled';
    if (request?.sessionId !== undefined && request.sessionId !== this.session) {
      return {
        ok: false,
        cancelled: [],
        reasons: [`stale session: live session is ${this.session}`],
        stale: true,
      };
    }
    if (request?.intentRevision !== undefined && request.intentRevision !== this.intentRev) {
      return {
        ok: false,
        cancelled: [],
        reasons: [`stale intent revision: live revision is ${this.intentRev}`],
        stale: true,
      };
    }
    const planId = typeof request?.planId === 'string' && request.planId.length > 0 ? request.planId : undefined;
    // `planId` takes precedence over `taskId` when both are supplied.
    const taskId =
      planId === undefined && typeof request?.taskId === 'string' && request.taskId.length > 0
        ? request.taskId
        : undefined;
    const matches = (task: TaskSubmission): boolean => {
      if (planId !== undefined && task.planId !== planId) return false;
      if (taskId !== undefined && task.taskId !== taskId) return false;
      return true;
    };

    const cancelled: string[] = [];
    // Queued tasks were never started: write their terminal result right away.
    const keep: PreparedTask[] = [];
    for (const prepared of this.queue) {
      if (matches(prepared.task)) {
        cancelled.push(prepared.task.taskId);
        this.taskIds.set(prepared.task.taskId, 'terminal');
        this.emitTerminal({
          taskId: prepared.task.taskId,
          skillId: prepared.task.skillId,
          planId: prepared.task.planId,
          stepIndex: prepared.task.stepIndex,
          status: 'cancelled',
          effectState: 'known',
          durationMs: 0,
          reason,
          cancelReason: reason,
        });
      } else {
        keep.push(prepared);
      }
    }
    this.queue = keep;

    const rt = this.current;
    if (rt && !rt.finished && !rt.stopStarted && matches(rt.task)) {
      cancelled.push(rt.task.taskId);
      void this.stopTask(rt, { statusOnSuccess: 'cancelled', reason, cancelReason: reason });
    }
    if (cancelled.length === 0) {
      return { ok: false, cancelled: [], reasons: ['no matching task'], stale: false };
    }
    return { ok: true, cancelled, reasons: [], stale: false };
  }

  result(taskId: string): TaskResult | null {
    if (typeof taskId !== 'string' || taskId.length === 0) return null;
    return this.ledger.get(taskId);
  }

  state(): SchedulerState {
    const current = this.current;
    const view: ActiveTaskView | null = current
      ? {
          taskId: current.task.taskId,
          skillId: current.task.skillId,
          priority: current.priority,
          origin: current.origin,
          startedAt: current.startedAt,
          ...(current.task.planId !== undefined ? { planId: current.task.planId } : {}),
          ...(current.task.stepIndex !== undefined ? { stepIndex: current.task.stepIndex } : {}),
        }
      : null;
    return {
      sessionId: this.session,
      intentRevision: this.intentRev,
      state: this.stateName,
      faults: this.faults.map((fault) => ({ ...fault })),
      current: view,
      queueDepth: this.queue.length,
      bodyOperations: this.bodyOperations,
      metrics: this.metrics.snapshot(),
    };
  }

  sessionId(): string {
    return this.session;
  }

  intentRevision(): number {
    return this.intentRev;
  }

  /**
   * Starts a new session (spawn / disconnect / respawn / dimension change):
   * bumps the session id and cancels the running task plus every queued task so
   * old actions are not continued automatically. It never clears a fault.
   */
  beginSession(reason: string): string {
    this.sessionCounter += 1;
    this.session = `s-${this.sessionCounter}`;
    this.shared.clear();
    const label = `session change: ${reason}`;
    const rt = this.current;
    if (rt && !rt.finished) {
      void this.stopTask(rt, { statusOnSuccess: 'cancelled', reason: label, cancelReason: 'session-change' });
    }
    this.drainQueue('cancelled', label, 'session-change');
    this.refreshIdle();
    return this.session;
  }

  /** Bumps the intent revision; `stop` cancels all work, `command` preempts proactive work. */
  beginIntent(reason: string, kind: 'command' | 'stop'): number {
    this.intentRev += 1;
    if (kind === 'stop') {
      const label = `stop intent: ${reason}`;
      const rt = this.current;
      if (rt && !rt.finished) {
        void this.stopTask(rt, { statusOnSuccess: 'cancelled', reason: label, cancelReason: reason });
      }
      this.drainQueue('cancelled', label, reason);
      this.refreshIdle();
    } else if (kind === 'command') {
      // A fresh player command immediately clears any background proactive task
      // so the bot never lingers on self-initiated work while waiting for a plan.
      const rt = this.current;
      if (rt && !rt.finished && !rt.stopStarted && rt.priority === PRIORITY.Proactive) {
        void this.stopTask(rt, {
          statusOnSuccess: 'preempted',
          reason: `preempted by host command: ${reason}`,
          cancelReason: 'host-command',
        });
      }
    }
    return this.intentRev;
  }

  clearFault(reason?: string): { ok: boolean; reasons: string[] } {
    const reasons: string[] = [];
    const current = this.current;
    if (current !== null) reasons.push(`task still active: ${current.task.taskId}`);
    if (this.stateName === 'handover') reasons.push('handover/stop is still in progress');
    if (this.stopWaiters.size > 0) reasons.push(`${this.stopWaiters.size} stop adapter promise(s) still pending`);
    if (this.queue.length > 0) reasons.push(`${this.queue.length} queued task(s) pending`);
    if (this.bodyOperations > 0) reasons.push(`${this.bodyOperations} tracked native operation(s) still in flight`);
    if (this.inFlightRuns.size > 0) reasons.push(`${this.inFlightRuns.size} skill run promise(s) still pending`);

    if (reasons.length === 0) {
      const readIdle = (): boolean => {
        try {
          const raw = this.deps.idleCheck ? this.deps.idleCheck() : this.defaultIdleCheck();
          if (typeof raw === 'boolean') return raw;
          this.refreshIdle();
          return this.idleCache;
        } catch {
          return false;
        }
      };
      let idle = readIdle();
      if (!idle && typeof this.deps.quiescePlugins === 'function') {
        const busyBefore = this.safeBusyReasons();
        try {
          this.deps.quiescePlugins();
        } catch {
          // ignore quiesce errors and re-check idleness below
        }
        idle = readIdle();
        if (idle) {
          this.log('quiesced leaked plugin state during clearFault', { busy: busyBefore });
        }
      }
      if (!idle) {
        const busy = this.safeBusyReasons();
        reasons.push(
          busy.length > 0
            ? `plugins report the body is not idle (${busy.join(', ')})`
            : 'plugins report the body is not idle',
        );
      }
    }
    if (reasons.length > 0) {
      this.log('clearFault refused', { reasons });
      return { ok: false, reasons };
    }
    if (this.stateName === 'fault') {
      this.faults = [];
      this.stateName = 'idle';
      this.metrics.increment('faultsCleared');
      this.telemetryMark('scheduler:fault:clear', { reason: reason ?? '' });
      this.log('scheduler fault cleared', { reason: reason ?? '' });
    }
    this.refreshIdle();
    return { ok: true, reasons: [] };
  }

  eventsAfter(cursor: number, limit = DEFAULT_EVENT_PAGE): EventPage {
    if (typeof cursor !== 'number' || !Number.isInteger(cursor) || cursor < 0) {
      throw new TypeError('eventsAfter: cursor must be a non-negative integer');
    }
    const pageSize =
      typeof limit === 'number' && Number.isInteger(limit) && limit > 0 ? Math.min(limit, MAX_EVENT_PAGE) : DEFAULT_EVENT_PAGE;

    let effective = cursor;
    let gap = false;
    if (effective > this.eventCursor) {
      // Cursor from a previous process: the log restarted, resume from the tail.
      gap = true;
      effective = this.eventCursor;
    }
    if (effective < this.eventGapFloor) gap = true;

    const events = this.events.filter((event) => event.cursor > effective).slice(0, pageSize);
    const last = events.length > 0 ? events[events.length - 1] : undefined;
    return {
      events,
      nextCursor: last ? last.cursor : effective,
      gap,
    };
  }

  onTaskEnd(listener: (result: TaskResult) => void): () => void {
    this.taskEndListeners.add(listener);
    return () => {
      this.taskEndListeners.delete(listener);
    };
  }

  onPlanEnd(listener: (planId: string, status: PlanStatus) => void): () => void {
    this.planEndListeners.add(listener);
    return () => {
      this.planEndListeners.delete(listener);
    };
  }

  // -------------------------------------------------------------------------
  // Extra surface used by the plan executor, the bridge and the RL bridge
  // -------------------------------------------------------------------------

  /** Pushes a plan_end event and notifies plan listeners (called by PlanExecutor). */
  notePlanEnd(planId: string, status: PlanStatus): void {
    if (typeof planId !== 'string' || planId.length === 0 || !isPlanStatus(status)) return;
    const event: TaskEvent = {
      cursor: ++this.eventCursor,
      ts: this.now(),
      kind: 'plan_end',
      planId,
      planStatus: status,
    };
    this.pushEvent(event);
    for (const listener of [...this.planEndListeners]) {
      try {
        listener(planId, status);
      } catch (err) {
        this.log('plan end listener failed', { error: errorMessage(err) });
      }
    }
  }

  reserveTaskIds(ids: string[]): { ok: boolean; conflicts: string[] } {
    if (!Array.isArray(ids) || ids.length === 0) {
      return { ok: false, conflicts: ['no task ids supplied'] };
    }
    const conflicts: string[] = [];
    const seen = new Set<string>();
    for (const id of ids) {
      if (typeof id !== 'string' || id.length === 0 || id.length > 200) {
        conflicts.push(typeof id === 'string' ? id : String(id));
        continue;
      }
      if (seen.has(id) || this.taskIds.has(id)) {
        conflicts.push(id);
        continue;
      }
      seen.add(id);
    }
    if (conflicts.length > 0) return { ok: false, conflicts };
    for (const id of ids) this.taskIds.set(id, 'reserved');
    return { ok: true, conflicts: [] };
  }

  /**
   * Registers a raw native body promise. The returned promise keeps the original
   * value/rejection; the scheduler only observes settlement.
   */
  trackOperation<T>(promise: Promise<T>, label?: string): Promise<T> {
    const token = this.current && !this.current.finished ? this.current.token : this.ownerToken;
    return this.trackOperationForToken(token, promise, label);
  }

  activeTaskId(): string | null {
    return this.current ? this.current.task.taskId : null;
  }

  /** True while the task is running or waiting in a queue. */
  isTaskInFlight(taskId: string): boolean {
    if (typeof taskId !== 'string' || taskId.length === 0) return false;
    const state = this.taskIds.get(taskId);
    return state === 'running' || state === 'queued';
  }

  /**
   * Identity state of a task id, for `/tasks/:id`:
   * `unknown` -> 404, `reserved|queued|running` -> 202, `terminal` -> 200/410
   * (use `results.lookup()` to tell a live body from an expired one).
   */
  taskState(taskId: string): 'unknown' | 'reserved' | 'queued' | 'running' | 'terminal' {
    if (typeof taskId !== 'string' || taskId.length === 0) return 'unknown';
    return this.taskIds.get(taskId) ?? 'unknown';
  }

  async isIdle(): Promise<boolean> {
    if (
      this.current !== null ||
      this.queue.length > 0 ||
      this.stopWaiters.size > 0 ||
      this.inFlightRuns.size > 0 ||
      this.bodyOperations > 0
    ) {
      return false;
    }
    try {
      return await this.checkIdle();
    } catch {
      return false;
    }
  }

  /** Skill lookup exposed for the plan executor (single source of truth). */
  getSkill(id: string): SkillDefinition<any> | undefined {
    if (typeof id !== 'string' || id.length === 0) return undefined;
    return this.deps.skillLookup?.(id);
  }

  // -------------------------------------------------------------------------
  // Submission
  // -------------------------------------------------------------------------

  private submitInner(submission: TaskSubmission, allowPlanPriority: boolean): SubmitOutcome {
    if (this.stateName === 'fault') {
      const fault = this.faults[this.faults.length - 1];
      return this.reject(
        'unavailable',
        `scheduler is faulted${fault ? ` (${fault.code}): ${fault.reason}` : ''}`,
      );
    }
    if (!submission || typeof submission !== 'object') {
      return this.reject('unavailable', 'submission must be an object');
    }
    const taskId = submission.taskId;
    if (typeof taskId !== 'string' || taskId.length < 1 || taskId.length > 200) {
      return this.reject('unavailable', 'taskId must be a non-empty string of at most 200 characters');
    }
    const skillId = submission.skillId;
    if (typeof skillId !== 'string' || skillId.length < 1 || skillId.length > 200) {
      return this.reject('unavailable', 'skillId must be a non-empty string of at most 200 characters');
    }
    const identity = this.identityProblem(submission);
    if (identity) return this.reject('unavailable', identity);

    const existing = this.taskIds.get(taskId);
    if (existing === 'queued' || existing === 'running' || existing === 'terminal') {
      return this.reject('unavailable', `taskId ${taskId} already ${existing === 'terminal' ? 'has a terminal result' : `is ${existing}`}`);
    }
    if (this.ledger.atCapacity() && !this.ledger.identityKnown(taskId)) {
      return this.reject('unavailable', `result ledger is full (${this.ledger.capacityLimit()} identities); refusing new work`);
    }

    const skill = this.getSkill(skillId);
    if (!skill) return this.reject('unavailable', `unknown skill: ${skillId}`);
    if (skill.interruptible !== true && skill.interruptible !== false) {
      return this.reject('unavailable', `skill ${skillId} has an invalid interruptible flag`);
    }

    const priorityResult = enforcedPriority(submission, allowPlanPriority);
    if (!priorityResult.ok) return this.reject('unavailable', priorityResult.reason);
    const priority = priorityResult.priority;

    // Proactive tasks (Priority 4) are strictly idle-only: they never preempt
    // and never queue behind active or pending work.
    if (
      priority === PRIORITY.Proactive &&
      (this.current !== null || this.queue.length > 0 || this.stateName !== 'idle')
    ) {
      return this.reject('unavailable', 'proactive tasks only run when scheduler is idle');
    }

    let params: Record<string, unknown>;
    if (skill.paramsSchema) {
      const bound = compileParams(skill.paramsSchema)(submission.params ?? {});
      if (!bound.ok) {
        return this.reject('unavailable', `invalid params for ${skillId}: ${bound.reasons.join('; ')}`);
      }
      params = bound.value;
    } else {
      const rawParams = submission.params;
      if (rawParams != null && (typeof rawParams !== 'object' || Array.isArray(rawParams))) {
        return this.reject('unavailable', 'params must be an object');
      }
      params = rawParams ? { ...(rawParams as Record<string, unknown>) } : {};
    }

    if (submission.timeoutMs !== undefined) {
      const timeoutMs = submission.timeoutMs;
      if (
        typeof timeoutMs !== 'number' ||
        !Number.isInteger(timeoutMs) ||
        timeoutMs < 1 ||
        timeoutMs > MAX_SUBMISSION_TIMEOUT_MS
      ) {
        return this.reject('unavailable', `timeoutMs must be an integer in 1..${MAX_SUBMISSION_TIMEOUT_MS}`);
      }
    }

    const hadReservation = existing === 'reserved';
    if (!hadReservation) this.taskIds.set(taskId, 'reserved');

    // Preconditions are checked against the *live* body before the task is
    // accepted (and again right before it starts, after any handover).
    let pre: { ok: boolean; reasons: string[] };
    try {
      pre = skill.preconditions(this.buildContextForPreconditions(), params);
    } catch (err) {
      pre = { ok: false, reasons: [`precondition error: ${errorMessage(err)}`] };
    }
    if (!pre || pre.ok !== true) {
      if (!hadReservation) this.taskIds.delete(taskId);
      const reasons = pre?.reasons?.length ? pre.reasons : ['preconditions failed'];
      return this.reject('unavailable', reasons.join('; '));
    }

    const prepared: PreparedTask = {
      task: { ...submission, taskId, skillId, priority },
      skill,
      params,
      priority,
      origin: submission.origin,
      seq: 0,
    };
    this.metrics.increment('submitted');

    if (this.current === null) {
      this.startTask(prepared);
      return { accepted: true };
    }

    this.enqueue(prepared);
    const current = this.current;
    if (current && this.canPreempt(prepared, current)) {
      void this.stopTask(current, {
        statusOnSuccess: 'preempted',
        reason: `preempted by ${prepared.origin} task ${taskId} (priority ${priority})`,
        cancelReason: 'preempted',
      });
    }
    return { accepted: true };
  }

  private reject(status: 'unavailable' | 'cancelled' | 'failed', reason: string): SubmitOutcome {
    return { accepted: false, status, reasons: [reason] };
  }

  private identityProblem(submission: { sessionId?: string; intentRevision?: number }): string | null {
    if (submission.sessionId !== undefined && submission.sessionId !== this.session) {
      return `stale session: expected ${this.session}, got ${String(submission.sessionId)}`;
    }
    if (submission.intentRevision !== undefined && submission.intentRevision !== this.intentRev) {
      return `stale intent revision: expected ${this.intentRev}, got ${String(submission.intentRevision)}`;
    }
    return null;
  }

  /**
   * A lower priority number may preempt. Reflex tasks additionally gate on
   * `interrupt`: `all` may preempt a non-interruptible task, while
   * `at-or-below` only preempts interruptible tasks at priority >= 2.
   */
  private canPreempt(prepared: PreparedTask, current: RunningTask): boolean {
    if (current.finished || current.stopStarted) return false;
    if (prepared.priority >= current.priority) return false;
    if (prepared.origin === 'reflex') {
      const mode = prepared.task.interrupt ?? 'at-or-below';
      if (mode === 'all') return true;
      return current.skill.interruptible === true && current.priority >= PRIORITY.Arbiter;
    }
    return true;
  }

  private enqueue(prepared: PreparedTask): void {
    prepared.seq = ++this.seqCounter;
    this.taskIds.set(prepared.task.taskId, 'queued');
    this.metrics.increment('queued');
    let index = this.queue.length;
    while (index > 0) {
      const previous = this.queue[index - 1];
      if (!previous || previous.priority <= prepared.priority) break;
      index -= 1;
    }
    this.queue.splice(index, 0, prepared);
  }

  // -------------------------------------------------------------------------
  // Execution
  // -------------------------------------------------------------------------

  private pump(): void {
    if (this.pumping) return;
    this.pumping = true;
    try {
      for (;;) {
        if (this.stateName === 'fault' || this.stateName === 'handover') return;
        if (this.current !== null) return;
        const next = this.queue.shift();
        if (!next) {
          this.stateName = 'idle';
          this.refreshIdle();
          return;
        }
        this.taskIds.set(next.task.taskId, 'queued');
        const started = this.startTask(next);
        if (!started) continue;
        return;
      }
    } finally {
      this.pumping = false;
    }
  }

  /** Returns false when the task could not start (terminal result already written). */
  private startTask(prepared: PreparedTask): boolean {
    const task = prepared.task;
    // Identity and world state may have changed while the task waited in a queue.
    const identity = this.identityProblem(task);
    if (identity) {
      this.taskIds.set(task.taskId, 'terminal');
      this.emitTerminal({
        taskId: task.taskId,
        skillId: task.skillId,
        planId: task.planId,
        stepIndex: task.stepIndex,
        status: 'unavailable',
        effectState: 'known',
        durationMs: 0,
        reason: identity,
      });
      return false;
    }
    let pre: { ok: boolean; reasons: string[] };
    try {
      pre = prepared.skill.preconditions(this.buildContextForPreconditions(), prepared.params);
    } catch (err) {
      pre = { ok: false, reasons: [`precondition error: ${errorMessage(err)}`] };
    }
    if (!pre || pre.ok !== true) {
      const reasons = pre?.reasons?.length ? pre.reasons : ['preconditions failed'];
      this.taskIds.set(task.taskId, 'terminal');
      this.emitTerminal({
        taskId: task.taskId,
        skillId: task.skillId,
        planId: task.planId,
        stepIndex: task.stepIndex,
        status: 'unavailable',
        effectState: 'known',
        durationMs: 0,
        reason: reasons.join('; '),
      });
      return false;
    }

    const token = ++this.ownerToken;
    const controller = new AbortController();
    const rt: RunningTask = {
      task,
      skill: prepared.skill,
      params: prepared.params,
      priority: prepared.priority,
      origin: prepared.origin,
      seq: prepared.seq,
      token,
      startedAt: this.now(),
      controller,
      ctx: undefined as unknown as SkillContext,
      runPromise: undefined as unknown as Promise<SkillRunResult>,
      runSettled: false,
      cancelPromise: Promise.resolve(),
      stopStarted: false,
      stopPromise: null,
      finished: false,
      timeoutMs: 0,
      cleanupMs: this.cleanupFor(prepared.skill),
    };
    rt.ctx = this.buildContext(rt);

    this.current = rt;
    this.stateName = 'running';
    this.taskIds.set(task.taskId, 'running');
    this.telemetryMark('task:start', {
      taskId: task.taskId,
      skillId: task.skillId,
      priority: rt.priority,
      origin: rt.origin,
      planId: task.planId,
      stepIndex: task.stepIndex,
    });
    this.log('task start', { taskId: task.taskId, skillId: task.skillId, priority: rt.priority, origin: rt.origin });

    let runPromise: Promise<SkillRunResult>;
    const botAny = rt.ctx.bot as any;
    const needsAutoWake =
      task.skillId !== 'sleep' &&
      task.skillId !== 'presence_look_host' &&
      botAny?.isSleeping === true &&
      typeof botAny?.wake === 'function';
    try {
      if (needsAutoWake) {
        this.log('auto-waking bot from bed before skill', { taskId: task.taskId, skillId: task.skillId });
        runPromise = (async () => {
          try {
            await Promise.race([
              Promise.resolve(botAny.wake()),
              new Promise((resolve) => setTimeout(resolve, 1500)),
            ]);
          } catch {
            // Best-effort wake; still proceed to skill execution.
          }
          return await prepared.skill.run(rt.ctx, prepared.params, controller.signal);
        })();
      } else {
        runPromise = Promise.resolve(prepared.skill.run(rt.ctx, prepared.params, controller.signal));
      }
    } catch (err) {
      runPromise = Promise.reject(err);
    }
    rt.runPromise = runPromise;
    this.inFlightRuns.add(runPromise);
    runPromise.then(
      (value) => {
        rt.runSettled = true;
        if (value && typeof value === 'object') rt.settledResult = value;
        this.inFlightRuns.delete(runPromise);
        this.onRunResolved(rt, value);
        this.refreshIdle();
      },
      (err) => {
        rt.runSettled = true;
        this.inFlightRuns.delete(runPromise);
        this.onRunRejected(rt, err);
        this.refreshIdle();
      },
    );

    const limit = this.runtimeLimit(prepared);
    if (Number.isFinite(limit)) {
      rt.timeoutMs = limit;
      rt.watchdog = setTimeout(() => this.onWatchdog(rt), Math.max(1, limit));
    }
    return true;
  }

  private runtimeLimit(prepared: PreparedTask): number {
    const skillLimit =
      typeof prepared.skill.maxRuntimeMs === 'number' &&
      Number.isFinite(prepared.skill.maxRuntimeMs) &&
      prepared.skill.maxRuntimeMs > 0
        ? prepared.skill.maxRuntimeMs
        : Infinity;
    const submissionLimit =
      typeof prepared.task.timeoutMs === 'number' && Number.isFinite(prepared.task.timeoutMs)
        ? prepared.task.timeoutMs
        : Infinity;
    return Math.min(skillLimit, submissionLimit);
  }

  private cleanupFor(skill: SkillDefinition<any>): number {
    if (typeof skill.cleanupMs === 'number' && Number.isInteger(skill.cleanupMs) && skill.cleanupMs > 0) {
      return skill.cleanupMs;
    }
    return this.defaultCleanupMs;
  }

  private onWatchdog(rt: RunningTask): void {
    if (rt.finished || rt.stopStarted) return;
    const reason = `task ${rt.task.taskId} exceeded its ${rt.timeoutMs}ms runtime limit`;
    this.log('task watchdog fired', { taskId: rt.task.taskId, timeoutMs: rt.timeoutMs });
    void this.stopTask(rt, { statusOnSuccess: 'timeout', reason, cancelReason: 'timeout' });
  }

  private onRunResolved(rt: RunningTask, value: SkillRunResult | undefined): void {
    if (rt.finished || rt.stopStarted) return;
    this.clearWatchdog(rt);
    const result = value ?? {};
    const effect: EffectState = result.effectState === 'unknown' ? 'unknown' : 'known';
    if (result.ok === false) {
      this.finish(rt, 'failed', effect, {
        reason: result.reason ?? 'skill reported failure',
        metrics: result.metrics,
        data: result.data,
        retrySafe: result.retrySafe,
      });
      return;
    }
    this.finish(rt, 'success', effect, {
      reason: result.reason,
      metrics: result.metrics,
      data: result.data,
      retrySafe: result.retrySafe,
    });
  }

  private onRunRejected(rt: RunningTask, err: unknown): void {
    if (rt.finished || rt.stopStarted) return;
    this.clearWatchdog(rt);
    const code = (err as { code?: unknown } | null)?.code;
    if (err instanceof StopTimeoutError || code === 'STOP_TIMEOUT') {
      const reason = `STOP_TIMEOUT: ${errorMessage(err)}`;
      this.enterFault('STOP_TIMEOUT', reason);
      this.drainQueue('unavailable', 'scheduler fault: active task did not stop (STOP_TIMEOUT)');
      this.finish(rt, 'timeout', 'unknown', { reason, retrySafe: false });
      return;
    }
    const effect: EffectState = (err as { effectState?: unknown } | null)?.effectState === 'unknown' ? 'unknown' : 'known';
    this.finish(rt, 'failed', effect, {
      reason: errorMessage(err),
      retrySafe: effect === 'unknown' ? false : undefined,
    });
  }

  private clearWatchdog(rt: RunningTask): void {
    if (rt.watchdog !== undefined) {
      clearTimeout(rt.watchdog);
      rt.watchdog = undefined;
    }
  }

  /** The single terminal-write path for real and synthetic results. */
  private finish(
    rt: RunningTask,
    status: TaskStatus,
    effectState: EffectState,
    extras: {
      reason?: string;
      cancelReason?: string;
      metrics?: Record<string, number>;
      data?: Record<string, unknown>;
      retrySafe?: boolean;
    },
  ): void {
    if (rt.finished) return;
    rt.finished = true;
    this.clearWatchdog(rt);
    if (this.current === rt) this.current = null;
    this.taskIds.set(rt.task.taskId, 'terminal');
    if (this.stateName !== 'fault') this.stateName = 'idle';
    // If no task, no tracked native op, and no stop waiter remains, clear any
    // leaked plugin state (e.g. a pathfinder goal left behind by a noPath goto)
    // before the next idle task can inherit it and trip STOP_TIMEOUT.
    if (
      this.current === null &&
      this.stateName === 'idle' &&
      this.bodyOperations === 0 &&
      this.stopWaiters.size === 0 &&
      typeof this.deps.quiescePlugins === 'function'
    ) {
      try {
        const raw = this.deps.idleCheck ? this.deps.idleCheck() : this.defaultIdleCheck();
        if (raw === false) {
          const busy = this.safeBusyReasons();
          this.deps.quiescePlugins();
          this.log('quiesced leaked plugin state after task finish', {
            taskId: rt.task.taskId,
            busy,
          });
        }
      } catch {
        // ignore best-effort post-finish hygiene
      }
    }
    const durationMs = Math.max(0, this.now() - rt.startedAt);
    this.emitTerminal({
      taskId: rt.task.taskId,
      skillId: rt.task.skillId,
      planId: rt.task.planId,
      stepIndex: rt.task.stepIndex,
      status,
      effectState,
      durationMs,
      reason: extras.reason,
      cancelReason: extras.cancelReason,
      metrics: extras.metrics,
      data: extras.data,
      retrySafe: extras.retrySafe,
    });
    // A terminal listener may already have submitted (and started) the next
    // task; pump() only advances when the body is still free.
    this.pump();
    this.refreshIdle();
  }

  private emitTerminal(args: TerminalArgs): TaskResult {
    const result: TaskResult = {
      taskId: args.taskId,
      skillId: args.skillId,
      status: args.status,
      durationMs: Math.max(0, args.durationMs),
      effectState: args.effectState,
    };
    if (args.planId !== undefined) result.planId = args.planId;
    if (args.stepIndex !== undefined) result.stepIndex = args.stepIndex;
    if (args.reason !== undefined) result.reason = args.reason;
    if (args.cancelReason !== undefined) result.cancelReason = args.cancelReason;
    if (args.metrics !== undefined) result.metrics = { ...args.metrics };
    if (args.data !== undefined) result.data = { ...args.data };
    if (args.retrySafe !== undefined) result.retrySafe = args.retrySafe;

    try {
      this.ledger.put(result);
    } catch (err) {
      // Capacity is checked at submit time, but an in-flight task accepted before
      // the ledger filled can still land here. Keep the event/listener path alive.
      this.log('terminal result could not be stored', { taskId: args.taskId, error: errorMessage(err) });
    }

    switch (args.status) {
      case 'success':
        this.metrics.increment('succeeded');
        break;
      case 'failed':
        this.metrics.increment('failed');
        break;
      case 'cancelled':
        this.metrics.increment('cancelled');
        break;
      case 'preempted':
        this.metrics.increment('preempted');
        break;
      case 'timeout':
        this.metrics.increment('timeouts');
        break;
      case 'unavailable':
        this.metrics.increment('unavailable');
        break;
    }
    this.metrics.recordOutcome('task.outcome', args.status === 'success');
    this.telemetryMark('task:end', {
      taskId: result.taskId,
      skillId: result.skillId,
      status: result.status,
      durationMs: result.durationMs,
      effectState: result.effectState,
      planId: result.planId,
      stepIndex: result.stepIndex,
    });
    this.log('task end', {
      taskId: result.taskId,
      status: result.status,
      durationMs: result.durationMs,
      effectState: result.effectState,
      ...(result.reason ? { reason: result.reason } : {}),
    });

    const event: TaskEvent = {
      cursor: ++this.eventCursor,
      ts: this.now(),
      kind: 'task_end',
      taskId: result.taskId,
      result,
    };
    this.pushEvent(event);
    this.notifyTaskEnd(result);
    return result;
  }

  private notifyTaskEnd(result: TaskResult): void {
    for (const listener of [...this.taskEndListeners]) {
      try {
        listener(result);
      } catch (err) {
        this.log('task end listener failed', { taskId: result.taskId, error: errorMessage(err) });
      }
    }
  }

  // -------------------------------------------------------------------------
  // Stop / cancel / handover
  // -------------------------------------------------------------------------

  private stopTask(rt: RunningTask, opts: StopOptions): Promise<void> {
    if (rt.stopPromise) return rt.stopPromise;
    rt.stopStarted = true;
    if (this.stateName !== 'fault') this.stateName = 'handover';
    rt.controller.abort();
    this.clearWatchdog(rt);
    this.telemetryMark('task:stop', { taskId: rt.task.taskId, reason: opts.reason });

    // Invoke the skill cancel immediately and keep its *raw* promise.
    let cancelPromise: Promise<void>;
    try {
      const raw = rt.skill.cancel ? rt.skill.cancel(rt.ctx, rt.params, opts.reason) : undefined;
      cancelPromise = Promise.resolve(raw).then(
        () => undefined,
        (err) => {
          rt.cancelError = errorMessage(err);
        },
      );
    } catch (err) {
      rt.cancelError = errorMessage(err);
      cancelPromise = Promise.resolve();
    }
    rt.cancelPromise = cancelPromise;

    const stopPromise = this.runStop(rt, opts, cancelPromise);
    rt.stopPromise = stopPromise;
    this.stopWaiters.add(stopPromise);
    void stopPromise.then(
      () => {
        this.stopWaiters.delete(stopPromise);
        this.refreshIdle();
      },
      () => {
        this.stopWaiters.delete(stopPromise);
        this.refreshIdle();
      },
    );
    return stopPromise;
  }

  private async runStop(rt: RunningTask, opts: StopOptions, cancelPromise: Promise<void>): Promise<void> {
    const cleanupMs = Math.max(1, rt.cleanupMs);
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeoutPromise = new Promise<'timeout'>((resolve) => {
      timer = setTimeout(() => resolve('timeout'), cleanupMs);
    });
    let polling = true;
    const settledPromise = (async (): Promise<'stopped'> => {
      // Wait for the skill run and the raw cancel promise. Native operations are
      // tracked separately (below) and are *not* shortcut by Promise.race.
      await Promise.allSettled([rt.runPromise, cancelPromise]);
      while (polling) {
        if (this.opsFor(rt.token) === 0) {
          let idle = false;
          try {
            idle = await this.checkIdle();
          } catch {
            idle = false;
          }
          if (idle) return 'stopped';
        }
        await delayUnref(4);
      }
      return 'stopped';
    })().catch(() => 'stopped' as const);
    const outcome = await Promise.race([settledPromise, timeoutPromise]);
    if (timer !== undefined) clearTimeout(timer);
    polling = false;

    if (outcome === 'timeout') {
      // One last bounded re-check: a race may have settled just as the cleanup
      // window closed. Never block the fault path on a slow idle check.
      const ops = this.opsFor(rt.token);
      let idle = false;
      if (rt.runSettled && ops === 0) {
        idle = await Promise.race([
          this.checkIdle().catch(() => false),
          new Promise<boolean>((resolve) => {
            const bounded = setTimeout(() => resolve(false), Math.min(50, cleanupMs));
            bounded.unref?.();
          }),
        ]);
      }
      if (rt.runSettled && ops === 0 && idle) {
        this.completeStop(rt, opts);
        return;
      }
      this.handleStopTimeout(rt, opts, cleanupMs);
      return;
    }
    this.completeStop(rt, opts);
  }

  private completeStop(rt: RunningTask, opts: StopOptions): void {
    const partial = rt.settledResult;
    const effect: EffectState = partial?.effectState === 'unknown' ? 'unknown' : 'known';
    this.finish(rt, opts.statusOnSuccess, effect, {
      reason: opts.reason,
      cancelReason: opts.cancelReason,
      metrics: partial?.metrics,
      data: partial?.data,
      retrySafe: opts.statusOnSuccess === 'timeout' ? undefined : partial?.retrySafe,
    });
  }

  private handleStopTimeout(rt: RunningTask, opts: StopOptions, cleanupMs: number): void {
    this.metrics.increment('stopTimeouts');
    const reason = `STOP_TIMEOUT: ${rt.task.taskId} did not stop within ${cleanupMs}ms (${opts.reason})`;
    this.enterFault('STOP_TIMEOUT', reason);
    this.drainQueue('unavailable', 'scheduler fault: active task did not stop (STOP_TIMEOUT)');
    this.finish(rt, 'timeout', 'unknown', {
      reason,
      cancelReason: opts.cancelReason ?? 'stop-timeout',
      retrySafe: false,
    });
  }

  /** Terminally cancels (or fails) every queued task without starting it. */
  private drainQueue(status: TaskStatus, reason: string, cancelReason?: string): string[] {
    const queued = this.queue;
    this.queue = [];
    const ids: string[] = [];
    for (const prepared of queued) {
      ids.push(prepared.task.taskId);
      this.taskIds.set(prepared.task.taskId, 'terminal');
      this.emitTerminal({
        taskId: prepared.task.taskId,
        skillId: prepared.task.skillId,
        planId: prepared.task.planId,
        stepIndex: prepared.task.stepIndex,
        status,
        effectState: 'known',
        durationMs: 0,
        reason,
        cancelReason,
      });
    }
    return ids;
  }

  private enterFault(code: string, reason: string): void {
    const info: FaultInfo = { code, reason, at: this.now() };
    this.faults.push(info);
    if (this.faults.length > 20) this.faults.splice(0, this.faults.length - 20);
    this.stateName = 'fault';
    this.metrics.increment('faults');
    this.log(`scheduler fault ${code}: ${reason}`, { code });
    this.telemetryMark('scheduler:fault', { code, reason });
  }

  // -------------------------------------------------------------------------
  // Ownership, native-op tracking, idleness
  // -------------------------------------------------------------------------

  private buildContext(rt: RunningTask): SkillContext {
    const token = rt.token;
    return {
      bot: this.deps.bot,
      hostPlayer: this.deps.hostPlayer,
      shared: this.shared,
      observation: this.deps.observation,
      ownership: this.ownership,
      log: (message: string, extra?: Record<string, unknown>) => {
        this.log(message, { taskId: rt.task.taskId, ...extra });
      },
      telemetry: this.deps.telemetry,
      track: <T>(promise: Promise<T>, label?: string): Promise<T> =>
        this.trackOperationForToken(token, promise, label),
      nvnCombat: this.deps.nvnCombat ?? null,
    };
  }

  /** Context used for `preconditions` (no ownership token yet). */
  private buildContextForPreconditions(): SkillContext {
    const token = this.ownerToken;
    return {
      bot: this.deps.bot,
      hostPlayer: this.deps.hostPlayer,
      shared: this.shared,
      observation: this.deps.observation,
      ownership: this.ownership,
      log: (message: string, extra?: Record<string, unknown>) => this.log(message, extra),
      telemetry: this.deps.telemetry,
      track: <T>(promise: Promise<T>, label?: string): Promise<T> =>
        this.trackOperationForToken(token, promise, label),
      nvnCombat: this.deps.nvnCombat ?? null,
    };
  }

  private trackOperationForToken<T>(token: number, promise: Promise<T>, label?: string): Promise<T> {
    const tracked = Promise.resolve(promise);
    this.opsByToken.set(token, (this.opsByToken.get(token) ?? 0) + 1);
    const settle = (): void => {
      const current = this.opsByToken.get(token) ?? 0;
      if (current <= 1) this.opsByToken.delete(token);
      else this.opsByToken.set(token, current - 1);
      this.refreshIdle();
    };
    tracked.then(settle, settle);
    if (label === undefined) {
      // Label is currently only used for diagnostics; keep the parameter part of
      // the public surface without emitting high-frequency telemetry.
    }
    return tracked;
  }

  private opsFor(token: number): number {
    return this.opsByToken.get(token) ?? 0;
  }

  private get bodyOperations(): number {
    let total = 0;
    for (const count of this.opsByToken.values()) total += count;
    return total;
  }

  private async checkIdle(): Promise<boolean> {
    if (this.deps.idleCheck) return Boolean(await this.deps.idleCheck());
    return this.defaultIdleCheck();
  }

  /**
   * Defensive plugin idleness check. A read error counts as NOT idle: unknown
   * state is never treated as a confirmed stop.
   */
  private safeBusyReasons(): string[] {
    if (typeof this.deps.busyReasons !== 'function') return [];
    try {
      const reasons = this.deps.busyReasons();
      return Array.isArray(reasons) ? reasons.filter((r): r is string => typeof r === 'string' && r.length > 0) : [];
    } catch {
      return [];
    }
  }

  private defaultIdleCheck(): boolean {
    const bot = this.deps.bot as unknown as Record<string, any>;
    try {
      const pathfinder = bot?.pathfinder;
      if (pathfinder) {
        const moving = typeof pathfinder.isMoving === 'function' ? pathfinder.isMoving() : pathfinder.moving;
        if (moving === true) return false;
        if (typeof pathfinder.isMining === 'function' && pathfinder.isMining() === true) return false;
        if (typeof pathfinder.isBuilding === 'function' && pathfinder.isBuilding() === true) return false;
        if (pathfinder.goal != null) return false;
      }
      if (bot?.targetDigBlock != null) return false;
      const pvp = bot?.pvp;
      if (pvp && pvp.target != null) return false;
      const collect = bot?.collectBlock;
      if (collect) {
        if (collect.collecting != null) return false;
        if (Array.isArray(collect.targets) && collect.targets.length > 0) return false;
      }
      // mineflayer-tool has no persistent target state; only treat explicitly
      // present busy markers as "not idle" (equipForBlock promises are tracked
      // through ctx.track by the skills).
      const tool = bot?.tool;
      if (tool) {
        if (tool.busy === true || tool.target != null || tool.equipping != null) return false;
      }
      return true;
    } catch {
      return false;
    }
  }

  private refreshIdle(): void {
    if (this.current !== null || this.queue.length > 0 || this.stopWaiters.size > 0) {
      this.idleCache = false;
      return;
    }
    if (this.idleRefreshInFlight) return;
    this.idleRefreshInFlight = true;
    void (async () => {
      try {
        this.idleCache = await this.checkIdle();
      } catch {
        this.idleCache = false;
      } finally {
        this.idleRefreshInFlight = false;
      }
    })();
  }

  // -------------------------------------------------------------------------
  // Events and diagnostics
  // -------------------------------------------------------------------------

  private pushEvent(event: TaskEvent): void {
    this.events.push(event);
    if (this.events.length > MAX_EVENTS) {
      const dropped = this.events.shift();
      if (dropped) this.eventGapFloor = Math.max(this.eventGapFloor, dropped.cursor);
    }
  }

  private telemetryMark(kind: string, data?: Record<string, unknown>): void {
    try {
      this.deps.telemetry?.mark(kind, data);
    } catch (err) {
      this.log('telemetry sink failed', { kind, error: errorMessage(err) });
    }
  }

  private log(message: string, extra?: Record<string, unknown>): void {
    try {
      this.deps.log?.(message, extra);
    } catch {
      // A broken logger must never break scheduling.
    }
  }
}
