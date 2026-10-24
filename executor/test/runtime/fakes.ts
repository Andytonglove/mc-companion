/**
 * Hand-written test doubles for the runtime layer.
 *
 * `FakeScheduler` implements `SchedulerPort` from `core/types.ts` (never the
 * concrete TaskScheduler) and can optionally execute registered skills with a
 * minimal SkillContext, which is enough to exercise the RL episode channel and
 * the reflex skills without the real scheduler.
 */
import type { Bot } from 'mineflayer';
import type {
  CancelOutcome,
  CancelRequest,
  CommandKind,
  CommandRecord,
  EventPage,
  Observation,
  PlanStatus,
  SkillContext,
  SkillDefinition,
  SkillRunResult,
  SchedulerPort,
  SchedulerState,
  SubmitOutcome,
  TaskEvent,
  TaskResult,
  TaskSubmission,
} from '../../src/core/types.js';
import { isTaskStatus } from '../../src/core/types.js';
import { buildObservation } from '../../src/core/observation.js';
import type { CommandSink } from '../../src/core/chatRouter.js';
import type { RconCommandOptions, RconPort } from '../../src/rl/rcon.js';

export interface FakeSchedulerOptions {
  bot: Bot;
  hostPlayer?: string;
  skills?: readonly SkillDefinition<any>[];
  /** When false, submissions are recorded but skills are not executed. */
  autoRun?: boolean;
  observation?: () => Observation;
  now?: () => number;
}

interface RunningTask {
  submission: TaskSubmission;
  controller: AbortController;
  ctx: SkillContext;
  startedAt: number;
  terminal: boolean;
}

export class FakeScheduler implements SchedulerPort {
  readonly submissions: TaskSubmission[] = [];
  readonly cancels: CancelRequest[] = [];
  readonly rejections: Array<{ submission: TaskSubmission; outcome: SubmitOutcome }> = [];
  private readonly bot: Bot;
  private readonly autoRun: boolean;
  private readonly skills = new Map<string, SkillDefinition<any>>();
  private readonly observationFn: () => Observation;
  private readonly now: () => number;
  private session = 'session-1';
  private intentRev = 1;
  private serial = 0;
  private running: RunningTask | null = null;
  private queue: TaskSubmission[] = [];
  private readonly results = new Map<string, TaskResult>();
  private readonly events: TaskEvent[] = [];
  private cursor = 0;
  private taskEndListeners: Array<(result: TaskResult) => void> = [];
  private planEndListeners: Array<(planId: string, status: PlanStatus) => void> = [];
  private shared = new Map<string, unknown>();
  private ownership = 0;
  private fault: { code: string; reason: string; at: number } | null = null;

  constructor(options: FakeSchedulerOptions) {
    this.bot = options.bot;
    this.autoRun = options.autoRun ?? false;
    this.now = options.now ?? Date.now;
    this.observationFn =
      options.observation ??
      (() =>
        buildObservation(this.bot, {
          hostPlayer: options.hostPlayer ?? 'Owner',
          sessionId: () => this.session,
          log: () => undefined,
        }));
    for (const skill of options.skills ?? []) this.skills.set(skill.id, skill);
  }

  submit(submission: TaskSubmission): SubmitOutcome {
    this.submissions.push(submission);
    const skill = this.skills.get(submission.skillId);
    if (this.fault && this.fault.reason !== 'cleared') {
      const outcome: SubmitOutcome = { accepted: false, status: 'unavailable', reasons: ['scheduler faulted'] };
      this.rejections.push({ submission, outcome });
      return outcome;
    }
    if (!skill && this.autoRun) {
      const outcome: SubmitOutcome = { accepted: false, status: 'unavailable', reasons: [`unknown skill ${submission.skillId}`] };
      this.rejections.push({ submission, outcome });
      return outcome;
    }
    if (!this.autoRun) {
      this.writeResult(submission, { status: 'success', durationMs: 0 });
      return { accepted: true };
    }
    if (!this.running) {
      this.start(submission, skill as SkillDefinition<any>);
      return { accepted: true };
    }
    if (submission.priority < this.running.submission.priority) {
      this.preempt(this.running, 'preempted');
      this.start(submission, skill as SkillDefinition<any>);
      return { accepted: true };
    }
    this.queue.push(submission);
    return { accepted: true };
  }

  cancel(request: CancelRequest): CancelOutcome {
    this.cancels.push(request);
    const cancelled: string[] = [];
    const target = this.running;
    if (target && this.matches(target.submission, request)) {
      cancelled.push(target.submission.taskId);
      this.cancelRunning(target, request.reason ?? 'cancelled');
    }
    this.queue = this.queue.filter((submission) => {
      if (!this.matches(submission, request)) return true;
      cancelled.push(submission.taskId);
      this.writeResult(submission, { status: 'cancelled', durationMs: 0, cancelReason: request.reason });
      return false;
    });
    return { ok: true, cancelled, reasons: [], stale: false };
  }

  result(taskId: string): TaskResult | null {
    return this.results.get(taskId) ?? null;
  }

  state(): SchedulerState {
    return {
      sessionId: this.session,
      intentRevision: this.intentRev,
      state: this.running ? 'running' : 'idle',
      faults: this.fault && this.fault.reason !== 'cleared' ? [this.fault] : [],
      current: this.running
        ? {
            taskId: this.running.submission.taskId,
            skillId: this.running.submission.skillId,
            priority: this.running.submission.priority,
            origin: this.running.submission.origin,
            startedAt: this.running.startedAt,
            ...(this.running.submission.planId ? { planId: this.running.submission.planId } : {}),
          }
        : null,
      queueDepth: this.queue.length,
      bodyOperations: 0,
      metrics: {},
    };
  }

  sessionId(): string {
    return this.session;
  }

  intentRevision(): number {
    return this.intentRev;
  }

  beginSession(reason: string): string {
    void reason;
    this.session = `session-${++this.serial}`;
    return this.session;
  }

  beginIntent(reason: string, kind: 'command' | 'stop'): number {
    void reason;
    void kind;
    this.intentRev += 1;
    return this.intentRev;
  }

  clearFault(reason?: string): { ok: boolean; reasons: string[] } {
    void reason;
    this.fault = null;
    return { ok: true, reasons: [] };
  }

  eventsAfter(cursor: number, limit = 200): EventPage {
    const events = this.events.filter((event) => event.cursor > cursor).slice(0, limit);
    const nextCursor = events.length > 0 ? (events[events.length - 1]?.cursor ?? cursor) : Math.max(cursor, this.cursor);
    return { events, nextCursor, gap: false };
  }

  onTaskEnd(listener: (result: TaskResult) => void): () => void {
    this.taskEndListeners.push(listener);
    return () => {
      this.taskEndListeners = this.taskEndListeners.filter((item) => item !== listener);
    };
  }

  onPlanEnd(listener: (planId: string, status: PlanStatus) => void): () => void {
    this.planEndListeners.push(listener);
    return () => {
      this.planEndListeners = this.planEndListeners.filter((item) => item !== listener);
    };
  }

  // -- test helpers --------------------------------------------------------

  setFault(code: string, reason: string): void {
    this.fault = { code, reason, at: this.now() };
  }

  runningTaskId(): string | null {
    return this.running?.submission.taskId ?? null;
  }

  async waitForIdle(timeoutMs = 3000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while ((this.running || this.queue.length > 0) && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 2));
    }
  }

  // -- internals -----------------------------------------------------------

  private matches(submission: TaskSubmission, request: CancelRequest): boolean {
    if (request.planId) return submission.planId === request.planId;
    if (request.taskId) return submission.taskId === request.taskId;
    return true;
  }

  private start(submission: TaskSubmission, skill: SkillDefinition<any>): void {
    const controller = new AbortController();
    const ctx: SkillContext = {
      bot: this.bot,
      hostPlayer: 'Owner',
      shared: this.shared,
      observation: () => this.observationFn(),
      ownership: { current: () => this.ownership, holds: (token) => token === this.ownership },
      log: () => undefined,
      telemetry: { mark: () => undefined },
      track: <T>(promise: Promise<T>): Promise<T> => promise,
    };
    const running: RunningTask = { submission, controller, ctx, startedAt: this.now(), terminal: false };
    this.running = running;
    this.ownership += 1;
    void Promise.resolve()
      .then(() => skill.run(ctx, submission.params, controller.signal))
      .then(
        (value) => this.finish(running, value),
        (err: unknown) => this.finishError(running, err),
      );
    if (!controller.signal.aborted) return;
  }

  private finish(running: RunningTask, value: SkillRunResult | undefined): void {
    if (running.terminal) return;
    const result = value ?? {};
    const status = result.ok === false ? 'failed' : 'success';
    this.complete(running, {
      status,
      durationMs: this.now() - running.startedAt,
      ...(result.reason ? { reason: result.reason } : {}),
      ...(result.metrics ? { metrics: result.metrics } : {}),
      ...(result.data ? { data: result.data } : {}),
      ...(result.effectState ? { effectState: result.effectState } : {}),
    });
  }

  private finishError(running: RunningTask, err: unknown): void {
    if (running.terminal) return;
    const status = err instanceof Error && err.name === 'StopTimeoutError' ? 'timeout' : 'failed';
    this.complete(running, {
      status,
      durationMs: this.now() - running.startedAt,
      reason: err instanceof Error ? err.message : String(err),
    });
  }

  private cancelRunning(running: RunningTask, reason: string): void {
    const skill = this.skills.get(running.submission.skillId);
    try {
      void skill?.cancel?.(running.ctx, running.submission.params, reason);
    } catch {
      // ignore
    }
    this.complete(running, {
      status: 'cancelled',
      durationMs: this.now() - running.startedAt,
      cancelReason: reason,
    });
    this.ownership += 1;
  }

  private preempt(running: RunningTask, status: 'preempted'): void {
    const skill = this.skills.get(running.submission.skillId);
    try {
      void skill?.cancel?.(running.ctx, running.submission.params, status);
    } catch {
      // ignore
    }
    this.complete(running, { status, durationMs: this.now() - running.startedAt });
    this.ownership += 1;
  }

  private complete(running: RunningTask, partial: Omit<TaskResult, 'taskId' | 'skillId'>): void {
    running.terminal = true;
    this.running = null;
    running.controller.abort();
    const result: TaskResult = {
      taskId: running.submission.taskId,
      skillId: running.submission.skillId,
      ...partial,
    };
    this.writeResult(running.submission, partial);
    for (const listener of this.taskEndListeners) listener(result);
    this.startNext();
  }

  private startNext(): void {
    while (!this.running && this.queue.length > 0) {
      const next = this.queue.shift() as TaskSubmission;
      const skill = this.skills.get(next.skillId);
      if (!skill) {
        this.writeResult(next, { status: 'unavailable', durationMs: 0, reason: `unknown skill ${next.skillId}` });
        continue;
      }
      this.start(next, skill);
    }
  }

  private writeResult(
    submission: TaskSubmission,
    partial: Omit<TaskResult, 'taskId' | 'skillId'> & { status?: unknown },
  ): void {
    if (this.results.has(submission.taskId)) return;
    const status = isTaskStatus(partial.status) ? partial.status : 'success';
    const result: TaskResult = {
      taskId: submission.taskId,
      skillId: submission.skillId,
      durationMs: partial.durationMs ?? 0,
      status,
      ...(partial.reason ? { reason: partial.reason } : {}),
      ...(partial.cancelReason ? { cancelReason: partial.cancelReason } : {}),
      ...(partial.effectState ? { effectState: partial.effectState } : {}),
    };
    this.results.set(submission.taskId, result);
    this.cursor += 1;
    this.events.push({ cursor: this.cursor, ts: this.now(), kind: 'task_end', taskId: submission.taskId, result });
  }
}

export interface RecordedCommand {
  id: number;
  kind: CommandKind;
  text: string;
  from: string;
  sessionId: string;
  intentRevision: number;
  handledByRule?: boolean;
}

/** Structural CommandLog double for ChatRouter tests. */
export class FakeCommandLog implements CommandSink {
  readonly records: RecordedCommand[] = [];
  private nextId = 1;

  append(input: {
    kind: CommandKind;
    text: string;
    from: string;
    sessionId: string;
    intentRevision: number;
    handledByRule?: boolean;
  }): CommandRecord {
    const record: RecordedCommand = { id: this.nextId++, ...input };
    this.records.push(record);
    return { ...record, createdAt: Date.now(), status: 'pending' } as CommandRecord;
  }
}

/** RCON port double: records commands and delegates to a handler. */
export class FakeRcon implements RconPort {
  readonly commands: string[] = [];
  handler: (command: string) => string | Promise<string> = () => 'ok';

  async command(opts: RconCommandOptions): Promise<string> {
    this.commands.push(opts.command);
    return this.handler(opts.command);
  }
}

export function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (err: Error) => void } {
  let resolve!: (value: T) => void;
  let reject!: (err: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

export async function waitFor(predicate: () => boolean, timeoutMs = 3000, label = 'condition'): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${label}`);
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
}
