/**
 * Standing-mode (`follow`) and reflex-interrupted task auto-resume controller.
 *
 * Keeps `TaskScheduler` invariants untouched while delivering seamless
 * gameplay transitions:
 *  - When P0 safety/combat reflexes preempt an active `follow` or resumable
 *    player task (`collect_blocks`, `mine_blocks`, `go_to_host`, `attack_mob`)
 *    without changing `sessionId` or `intentRevision`, this controller remembers
 *    the remaining work and automatically resumes it once combat clears and the
 *    scheduler returns to `idle`.
 *  - Any host `stop`, new host command (`intentRevision` change), or
 *    death/respawn (`sessionId` change) immediately clears both the suspended
 *    task and standing follow mode.
 */
import type { SchedulerPort, TaskResult, TaskSubmission } from './types.js';
import { PRIORITY } from './types.js';

export interface TrackedPlayerTask {
  taskId: string;
  skillId: string;
  params: Record<string, unknown>;
  sessionId: string;
  intentRevision: number;
  resumesUsed?: number;
}

export interface TaskResumeDeps {
  scheduler: SchedulerPort;
  /** Delay after a reflex ends before resuming so nearby threats settle. */
  resumeDelayMs?: number;
  /** Maximum automatic resumes per intentRevision to prevent infinite loops. */
  maxResumes?: number;
  /** Optional safety check (e.g. no hostile mob within 6 blocks). */
  isAreaSafe?: () => boolean;
  now?: () => number;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

interface SuspendedWork {
  skillId: string;
  params: Record<string, unknown>;
  sessionId: string;
  intentRevision: number;
  resumesUsed: number;
}

interface StandingFollow {
  params: Record<string, unknown>;
  sessionId: string;
  intentRevision: number;
}

const RESUMABLE_SKILLS = new Set(['follow', 'go_to_host', 'collect_blocks', 'mine_blocks', 'attack_mob']);

function computeRemainingParams(
  skillId: string,
  origParams: Record<string, unknown>,
  result: TaskResult,
): Record<string, unknown> | null {
  if (skillId === 'follow' || skillId === 'go_to_host') {
    return { ...origParams };
  }
  const requested = typeof origParams.count === 'number' && Number.isFinite(origParams.count) ? origParams.count : 1;
  let done = 0;
  if (skillId === 'collect_blocks') {
    done = Number(result.metrics?.collected ?? result.data?.collected ?? 0);
  } else if (skillId === 'mine_blocks') {
    done = Number(result.metrics?.mined ?? result.data?.mined ?? 0);
  } else if (skillId === 'attack_mob') {
    done = Number(result.metrics?.killed ?? result.data?.killed ?? 0);
  }
  const remaining = Math.max(0, Math.floor(requested) - Math.max(0, Math.floor(done)));
  if (remaining <= 0) return null;
  return { ...origParams, count: remaining };
}

export class TaskResumeController {
  private readonly deps: TaskResumeDeps;
  private readonly resumeDelayMs: number;
  private readonly maxResumes: number;
  private readonly now: () => number;

  private readonly trackedTasks = new Map<string, TrackedPlayerTask>();
  private standingFollow: StandingFollow | null = null;
  private suspended: SuspendedWork | null = null;
  private resumeTimer: ReturnType<typeof setTimeout> | null = null;
  private seq = 0;
  private unsubscribe: (() => void) | null = null;

  constructor(deps: TaskResumeDeps) {
    this.deps = deps;
    this.resumeDelayMs = deps.resumeDelayMs ?? 600;
    this.maxResumes = deps.maxResumes ?? 3;
    this.now = deps.now ?? Date.now;
  }

  start(): void {
    if (this.unsubscribe) return;
    this.unsubscribe = this.deps.scheduler.onTaskEnd((result) => this.handleTaskEnd(result));
  }

  stop(): void {
    if (this.unsubscribe) {
      this.unsubscribe();
      this.unsubscribe = null;
    }
    this.clearTimer();
  }

  /** Record a player-initiated fast task so reflex preemption can resume it. */
  notePlayerTask(task: TrackedPlayerTask): void {
    this.clearTimer();
    this.suspended = null;
    this.trackedTasks.set(task.taskId, {
      ...task,
      params: { ...task.params },
      resumesUsed: task.resumesUsed ?? 0,
    });
    if (this.trackedTasks.size > 64) {
      const oldest = this.trackedTasks.keys().next().value;
      if (oldest) this.trackedTasks.delete(oldest);
    }
    if (task.skillId === 'follow') {
      this.standingFollow = {
        params: { ...task.params },
        sessionId: task.sessionId,
        intentRevision: task.intentRevision,
      };
    } else {
      // Explicit new non-follow host command replaces standing follow mode.
      this.standingFollow = null;
    }
  }

  /** Clear standing follow and any pending resume (host stop / new intent / death). */
  clear(reason?: string): void {
    this.clearTimer();
    this.standingFollow = null;
    this.suspended = null;
    if (reason) this.deps.log?.('task resume cleared', { reason });
  }

  private handleTaskEnd(result: TaskResult): void {
    const tracked = this.trackedTasks.get(result.taskId);
    if (tracked) {
      this.trackedTasks.delete(result.taskId);
      const preemptedByReflex =
        result.status === 'preempted' &&
        typeof result.reason === 'string' &&
        result.reason.includes('preempted by reflex') &&
        result.effectState !== 'unknown';

      if (preemptedByReflex && RESUMABLE_SKILLS.has(tracked.skillId)) {
        const liveSession = this.safeSessionId();
        const liveRevision = this.safeIntentRevision();
        if (liveSession === tracked.sessionId && liveRevision === tracked.intentRevision) {
          const resumesUsed = tracked.resumesUsed ?? 0;
          if (resumesUsed < this.maxResumes) {
            const nextParams = computeRemainingParams(tracked.skillId, tracked.params, result);
            if (nextParams) {
              this.suspended = {
                skillId: tracked.skillId,
                params: nextParams,
                sessionId: tracked.sessionId,
                intentRevision: tracked.intentRevision,
                resumesUsed,
              };
              this.deps.log?.('captured reflex-interrupted task for auto-resume', {
                skillId: tracked.skillId,
                params: nextParams,
                resumesUsed,
              });
            }
          }
        }
      } else if (result.status === 'cancelled' || result.status === 'success' || result.status === 'failed') {
        if (tracked.skillId === 'follow' && result.reason?.includes('host-stop')) {
          this.standingFollow = null;
          this.suspended = null;
        }
      }
      return;
    }

    // When a reflex task ends, schedule a seamless resume check if anything was paused.
    if (result.taskId.startsWith('reflex-')) {
      if (this.suspended || this.standingFollow) {
        this.scheduleResumeCheck(this.resumeDelayMs);
      }
    }
  }

  private scheduleResumeCheck(delayMs: number): void {
    this.clearTimer();
    this.resumeTimer = setTimeout(() => {
      this.resumeTimer = null;
      this.tryResume();
    }, Math.max(0, delayMs));
    this.resumeTimer.unref?.();
  }

  private tryResume(): void {
    const state = this.safeState();
    if (!state || state.state !== 'idle' || state.current !== null || state.queueDepth > 0) {
      return;
    }
    const liveSession = this.safeSessionId();
    const liveRevision = this.safeIntentRevision();

    // Drop stale records immediately if the host issued a new intent or died/respawned.
    if (
      this.suspended &&
      (this.suspended.sessionId !== liveSession || this.suspended.intentRevision !== liveRevision)
    ) {
      this.suspended = null;
    }
    if (
      this.standingFollow &&
      (this.standingFollow.sessionId !== liveSession || this.standingFollow.intentRevision !== liveRevision)
    ) {
      this.standingFollow = null;
    }
    if (!this.suspended && !this.standingFollow) return;

    if (this.deps.isAreaSafe && !this.deps.isAreaSafe()) {
      // Wait briefly for reflex/combat to finish clearing nearby hostiles.
      this.scheduleResumeCheck(Math.max(this.resumeDelayMs, 800));
      return;
    }

    const work = this.suspended
      ? {
          skillId: this.suspended.skillId,
          params: this.suspended.params,
          sessionId: this.suspended.sessionId,
          intentRevision: this.suspended.intentRevision,
          resumesUsed: this.suspended.resumesUsed + 1,
        }
      : {
          skillId: 'follow',
          params: this.standingFollow!.params,
          sessionId: this.standingFollow!.sessionId,
          intentRevision: this.standingFollow!.intentRevision,
          resumesUsed: 0,
        };
    this.suspended = null;

    const taskId = `resume-${work.skillId}-${this.now()}-${++this.seq}`;
    const submission: TaskSubmission = {
      taskId,
      skillId: work.skillId,
      params: { ...work.params },
      priority: PRIORITY.Player,
      origin: 'player',
      sessionId: work.sessionId,
      intentRevision: work.intentRevision,
    };
    try {
      const outcome = this.deps.scheduler.submit(submission);
      if (outcome.accepted) {
        this.trackedTasks.set(taskId, {
          taskId,
          skillId: work.skillId,
          params: { ...work.params },
          sessionId: work.sessionId,
          intentRevision: work.intentRevision,
          resumesUsed: work.resumesUsed,
        });
        this.deps.log?.('auto-resumed task after reflex', {
          taskId,
          skillId: work.skillId,
          params: work.params,
          resumesUsed: work.resumesUsed,
        });
      }
    } catch (err) {
      this.deps.log?.('auto-resume submit failed', {
        skillId: work.skillId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private clearTimer(): void {
    if (this.resumeTimer) {
      clearTimeout(this.resumeTimer);
      this.resumeTimer = null;
    }
  }

  private safeState() {
    try {
      return this.deps.scheduler.state();
    } catch {
      return null;
    }
  }

  private safeSessionId(): string {
    try {
      return this.deps.scheduler.sessionId();
    } catch {
      return 'unknown';
    }
  }

  private safeIntentRevision(): number {
    try {
      return this.deps.scheduler.intentRevision();
    } catch {
      return 0;
    }
  }
}
