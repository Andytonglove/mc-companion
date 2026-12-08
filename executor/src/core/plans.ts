/**
 * Atomic plan acceptance and sequential execution (spec sections 6.2-6.4).
 *
 * `accept` validates the *whole* raw request (1..4 steps), binds parameter
 * defaults through each skill's `paramsSchema`, reserves every task id through
 * the scheduler, and only then starts execution asynchronously. Duplicate
 * detection uses a fingerprint of the raw request with recursively sorted keys
 * and runs **before** stale/deadline checks, so an exact replay returns the
 * authoritative record instead of re-executing anything.
 *
 * Steps are executed one at a time; world preconditions are re-checked by the
 * scheduler right before each step starts, which is what allows step N to craft
 * an item that step N+1 needs. The first non-success step fails the plan; the
 * remaining steps are recorded as `cancelled` with `effectState: 'known'` and
 * `durationMs: 0`.
 */
import type {
  PlanAcceptOutcome,
  PlanRecord,
  PlanStatus,
  PlanStepRecord,
  Priority,
  SkillDefinition,
  TaskResult,
  TaskSubmission,
} from './types.js';

export type { PlanAcceptOutcome };
import { TaskScheduler } from './scheduler.js';
import { cloneParams, compileParams } from '../skills/params.js';

export const DEFAULT_PLAN_CAPACITY = 10_000;
export const MAX_PLAN_STEP_REASON = 200;
export const MAX_STEP_TIMEOUT_MS = 3_600_000;

export class PlanLedgerCapacityError extends Error {
  readonly code = 'PLAN_LEDGER_CAPACITY';

  constructor(message = 'plan ledger is at capacity') {
    super(message);
    this.name = 'PlanLedgerCapacityError';
  }
}

export class PlanLedger {
  private readonly plans = new Map<string, PlanRecord>();
  private readonly capacity: number;
  private readonly now: () => number;

  constructor(opts: { capacity?: number; now?: () => number } = {}) {
    this.capacity =
      Number.isInteger(opts.capacity) && (opts.capacity as number) > 0
        ? (opts.capacity as number)
        : DEFAULT_PLAN_CAPACITY;
    this.now = opts.now ?? Date.now;
  }

  get(planId: string): PlanRecord | null {
    if (typeof planId !== 'string' || planId.length === 0) return null;
    return this.plans.get(planId) ?? null;
  }

  /** Stores an accepted record. First write for a plan id wins. */
  put(record: PlanRecord): void {
    if (!record || typeof record !== 'object' || typeof record.planId !== 'string' || record.planId.length === 0) {
      throw new TypeError('PlanLedger.put: record.planId must be a non-empty string');
    }
    if (this.plans.has(record.planId)) return;
    if (this.plans.size >= this.capacity) {
      throw new PlanLedgerCapacityError(`plan ledger is full (${this.capacity} plans)`);
    }
    this.plans.set(record.planId, record);
  }

  /** Mutates a record, bumps its revision and stamps `updatedAt`. */
  update(planId: string, mutate: (record: PlanRecord) => void): PlanRecord | null {
    const record = this.plans.get(planId);
    if (!record) return null;
    mutate(record);
    record.revision += 1;
    record.updatedAt = this.now();
    return record;
  }

  size(): number {
    return this.plans.size;
  }

  capacityLimit(): number {
    return this.capacity;
  }

  atCapacity(): boolean {
    return this.plans.size >= this.capacity;
  }
}

export interface PlanExecutorDeps {
  scheduler: TaskScheduler;
  ledger: PlanLedger;
  now?: () => number;
  log?: (message: string, extra?: object) => void;
  /**
   * Verifies that a command id refers to a claimed, authoritative command.
   * Command-bound plans are refused when this dependency is missing (fail
   * closed). `kind` must be `'control'`: chat/query claims cannot authorise a
   * body plan.
   */
  claimLookup?: (commandId: number) => { ok: boolean; kind?: string };
  /** Overrides the scheduler's lookup (normally unnecessary). */
  skillLookup?: (id: string) => SkillDefinition<any> | undefined;
}

interface ParsedStep {
  taskId: string;
  skillId: string;
  params: Record<string, unknown>;
  timeoutMs?: number;
  reason?: string;
}

interface ParsedPlanRequest {
  sessionId: string;
  intentRevision: number;
  requestId: string;
  planId: string;
  commandId?: number;
  expiresAt?: number;
  rootFailureId?: string;
  steps: ParsedStep[];
}

interface PreparedStep {
  record: PlanStepRecord;
  timeoutMs?: number;
  reason?: string;
}

const PLAN_TOP_KEYS = new Set([
  'schemaVersion',
  'sessionId',
  'intentRevision',
  'requestId',
  'planId',
  'commandId',
  'expiresAt',
  'rootFailureId',
  'recoveryAttempt',
  'steps',
]);
const STEP_KEYS = new Set(['taskId', 'skillId', 'params', 'timeoutMs', 'reason']);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isBoundedId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 200;
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

/**
 * Deterministic JSON-safe serialisation with recursively sorted object keys.
 * Array order is preserved (it is meaningful for plans). `undefined`, functions
 * and symbols are omitted from objects and become `null` in arrays, matching
 * `JSON.stringify` semantics; non-finite numbers serialise as `null`.
 */
export function canonicalFingerprint(value: unknown): string {
  const seen = new WeakSet<object>();
  const encode = (input: unknown): string | undefined => {
    if (input === null) return 'null';
    switch (typeof input) {
      case 'string':
        return JSON.stringify(input);
      case 'number':
        return Number.isFinite(input) ? String(input) : 'null';
      case 'boolean':
        return input ? 'true' : 'false';
      case 'bigint':
        return JSON.stringify(input.toString());
      case 'undefined':
      case 'function':
      case 'symbol':
        return undefined;
      case 'object':
        break;
      default:
        return undefined;
    }
    if (Array.isArray(input)) {
      if (seen.has(input)) throw new TypeError('canonicalFingerprint: circular structure');
      seen.add(input);
      const parts = input.map((item) => encode(item) ?? 'null');
      seen.delete(input);
      return `[${parts.join(',')}]`;
    }
    const obj = input as Record<string, unknown>;
    const toJson = (obj as { toJSON?: unknown }).toJSON;
    if (typeof toJson === 'function') {
      return encode((toJson as () => unknown).call(obj));
    }
    if (seen.has(obj)) throw new TypeError('canonicalFingerprint: circular structure');
    seen.add(obj);
    const keys = Object.keys(obj).sort();
    const parts: string[] = [];
    for (const key of keys) {
      const encoded = encode(obj[key]);
      if (encoded === undefined) continue;
      parts.push(`${JSON.stringify(key)}:${encoded}`);
    }
    seen.delete(obj);
    return `{${parts.join(',')}}`;
  };
  return encode(value) ?? 'null';
}

export class PlanExecutor {
  private readonly deps: PlanExecutorDeps;
  private readonly scheduler: TaskScheduler;
  private readonly ledger: PlanLedger;
  private readonly now: () => number;
  private readonly skillLookup: (id: string) => SkillDefinition<any> | undefined;
  private readonly fingerprints = new Map<string, string>();
  private readonly requestIndex = new Map<string, string>();
  private readonly stepResolvers = new Map<string, (result: TaskResult) => void>();
  private readonly stepMeta = new Map<string, { timeoutMs?: number; reason?: string }[]>();
  private readonly planEndNotified = new Set<string>();
  private readonly unsubscribe: () => void;

  constructor(deps: PlanExecutorDeps) {
    this.deps = deps;
    this.scheduler = deps.scheduler;
    this.ledger = deps.ledger;
    this.now = deps.now ?? Date.now;
    this.skillLookup = deps.skillLookup ?? ((id: string) => deps.scheduler.getSkill(id));
    this.unsubscribe = this.scheduler.onTaskEnd((result) => this.handleTaskEnd(result));
  }

  /** Stops listening to scheduler terminal events (process shutdown / tests). */
  dispose(): void {
    this.unsubscribe();
  }

  accept(body: unknown): PlanAcceptOutcome {
    try {
      return this.acceptInner(body);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.log('plan accept failed unexpectedly', { error: message });
      return { ok: false, code: 'invalid', reasons: [`plan accept error: ${message}`] };
    }
  }

  get(planId: string): PlanRecord | null {
    return this.ledger.get(planId);
  }

  cancel(planId: string, reason?: string): { ok: boolean; reasons: string[] } {
    const record = this.ledger.get(planId);
    if (!record) return { ok: false, reasons: [`unknown plan ${planId}`] };
    if (record.status === 'cancelled') return { ok: true, reasons: [] };
    if (record.status === 'done' || record.status === 'failed') {
      return { ok: false, reasons: [`plan ${planId} already ${record.status}`] };
    }
    const label = typeof reason === 'string' && reason.trim().length > 0 ? reason.trim() : 'cancelled';
    // Cancel whatever scheduler work belongs to this plan (queued or running).
    this.scheduler.cancel({ planId, reason: label });
    this.ledger.update(planId, (current) => {
      for (let index = 0; index < current.steps.length; index += 1) {
        const step = current.steps[index];
        if (!step) continue;
        if (step.status === 'pending') {
          step.status = 'cancelled';
          step.result = {
            taskId: step.taskId,
            skillId: step.skillId,
            status: 'cancelled',
            durationMs: 0,
            effectState: 'known',
            reason: label,
            planId,
            stepIndex: index,
          };
        }
      }
      current.status = 'cancelled';
    });
    this.emitPlanEnd(planId, 'cancelled');
    return { ok: true, reasons: [] };
  }

  // -------------------------------------------------------------------------
  // Acceptance
  // -------------------------------------------------------------------------

  private acceptInner(body: unknown): PlanAcceptOutcome {
    if (!isPlainObject(body)) {
      return { ok: false, code: 'invalid', reasons: ['plan request must be a JSON object'] };
    }
    let fingerprint: string;
    try {
      fingerprint = canonicalFingerprint(body);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { ok: false, code: 'invalid', reasons: [`plan request is not JSON-safe: ${message}`] };
    }

    const planIdCandidate = typeof body.planId === 'string' ? body.planId : undefined;
    const requestIdCandidate = typeof body.requestId === 'string' ? body.requestId : undefined;

    // Duplicate check happens BEFORE stale/expiry checks: an exact replay of an
    // accepted request returns the authoritative record and never re-executes.
    if (planIdCandidate !== undefined && planIdCandidate.length > 0) {
      const existing = this.ledger.get(planIdCandidate);
      if (existing) {
        const stored = this.fingerprints.get(planIdCandidate);
        if (stored !== undefined && stored === fingerprint) {
          return { ok: true, plan: existing, duplicate: true };
        }
        return {
          ok: false,
          code: 'conflict',
          reasons: [`planId ${planIdCandidate} was already accepted with different content`],
        };
      }
      if (requestIdCandidate !== undefined && requestIdCandidate.length > 0) {
        const boundPlan = this.requestIndex.get(requestIdCandidate);
        if (boundPlan !== undefined && boundPlan !== planIdCandidate) {
          return {
            ok: false,
            code: 'conflict',
            reasons: [`requestId ${requestIdCandidate} is already bound to plan ${boundPlan}`],
          };
        }
      }
    }

    const parsed = this.parseRequest(body);
    if (!parsed.ok) return { ok: false, code: 'invalid', reasons: parsed.reasons };
    const request = parsed.value;

    // Stale identity: the plan belongs to the session/intent it was accepted in.
    if (request.sessionId !== this.scheduler.sessionId()) {
      return {
        ok: false,
        code: 'stale',
        reasons: [`stale session: live session is ${this.scheduler.sessionId()}`],
      };
    }
    if (request.intentRevision !== this.scheduler.intentRevision()) {
      return {
        ok: false,
        code: 'stale',
        reasons: [`stale intent revision: live revision is ${this.scheduler.intentRevision()}`],
      };
    }
    if (request.expiresAt !== undefined && request.expiresAt < this.now()) {
      return { ok: false, code: 'stale', reasons: [`plan expired at ${request.expiresAt}`] };
    }

    // Bind defaults and validate every step against the live skill schemas.
    const prepared: PreparedStep[] = [];
    const reasons: string[] = [];
    for (let index = 0; index < request.steps.length; index += 1) {
      const step = request.steps[index];
      if (!step) continue;
      const skill = this.skillLookup(step.skillId);
      if (!skill) {
        reasons.push(`step ${index}: unknown skill ${step.skillId}`);
        continue;
      }
      if (index < request.steps.length - 1 && step.skillId === 'follow') {
        const explicit = step.params?.durationMs;
        if (typeof explicit !== 'number' || !Number.isInteger(explicit) || explicit < 1) {
          reasons.push(`step ${index}: a non-last follow step must carry an explicit integer durationMs`);
          continue;
        }
      }
      let bound: Record<string, unknown>;
      if (skill.paramsSchema) {
        const compiled = compileParams(skill.paramsSchema)(step.params);
        if (!compiled.ok) {
          reasons.push(`step ${index} (${step.skillId}): ${compiled.reasons.join('; ')}`);
          continue;
        }
        bound = compiled.value;
      } else {
        bound = cloneParams(step.params);
      }
      const record: PlanStepRecord = {
        taskId: step.taskId,
        skillId: step.skillId,
        params: bound,
        status: 'pending',
      };
      if (canonicalFingerprint(bound) !== canonicalFingerprint(step.params)) {
        record.originalParams = cloneParams(step.params);
      }
      prepared.push({ record, timeoutMs: step.timeoutMs, reason: step.reason });
    }
    if (reasons.length > 0) return { ok: false, code: 'invalid', reasons };

    // Command-bound plans must reference a claimed control command.
    let priority: Priority = 3;
    if (request.commandId !== undefined) {
      if (!this.deps.claimLookup) {
        return {
          ok: false,
          code: 'invalid',
          reasons: ['command claims cannot be verified: no claim lookup configured'],
        };
      }
      const claim = this.deps.claimLookup(request.commandId);
      if (!claim || claim.ok !== true) {
        return {
          ok: false,
          code: 'invalid',
          reasons: [`command ${request.commandId} is not claimed`],
        };
      }
      if (claim.kind !== 'control') {
        return {
          ok: false,
          code: 'invalid',
          reasons: [`command ${request.commandId} kind ${String(claim.kind)} cannot authorise a body plan`],
        };
      }
      priority = 1;
    }

    if (this.ledger.atCapacity()) {
      return {
        ok: false,
        code: 'capacity',
        reasons: [`plan ledger is full (${this.ledger.capacityLimit()} plans); refusing new work`],
      };
    }

    // Reservations are complete before accept returns; execution starts after.
    const taskIds = prepared.map((step) => step.record.taskId);
    const reservation = this.scheduler.reserveTaskIds(taskIds);
    if (!reservation.ok) {
      return {
        ok: false,
        code: 'conflict',
        reasons: [`taskId already reserved: ${reservation.conflicts.join(', ')}`],
      };
    }

    const acceptedAt = this.now();
    const record: PlanRecord = {
      schemaVersion: '1',
      sessionId: request.sessionId,
      intentRevision: request.intentRevision,
      requestId: request.requestId,
      planId: request.planId,
      priority,
      acceptedAt,
      updatedAt: acceptedAt,
      revision: 1,
      status: 'accepted',
      steps: prepared.map((step) => step.record),
    };
    if (request.commandId !== undefined) record.commandId = request.commandId;
    if (request.expiresAt !== undefined) record.expiresAt = request.expiresAt;
    if (request.rootFailureId !== undefined) {
      record.rootFailureId = request.rootFailureId;
      record.recoveryAttempt = 1;
    }

    try {
      this.ledger.put(record);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { ok: false, code: 'capacity', reasons: [message] };
    }
    this.stepMeta.set(
      record.planId,
      prepared.map((step) => ({
        ...(step.timeoutMs !== undefined ? { timeoutMs: step.timeoutMs } : {}),
        ...(step.reason !== undefined ? { reason: step.reason } : {}),
      })),
    );
    this.fingerprints.set(record.planId, fingerprint);
    this.requestIndex.set(record.requestId, record.planId);

    // Never block the HTTP response on execution; reservations are already done.
    queueMicrotask(() => {
      void this.runPlan(record.planId);
    });
    return { ok: true, plan: record, duplicate: false };
  }

  private parseRequest(body: Record<string, unknown>): { ok: true; value: ParsedPlanRequest } | { ok: false; reasons: string[] } {
    const reasons: string[] = [];
    for (const key of Object.keys(body)) {
      if (!PLAN_TOP_KEYS.has(key)) reasons.push(`unexpected field: ${key}`);
    }
    if (body.schemaVersion !== '1') reasons.push('schemaVersion must be the string "1"');
    const sessionId = body.sessionId;
    if (!isBoundedId(sessionId)) reasons.push('sessionId must be a non-empty string of at most 200 characters');
    const intentRevision = body.intentRevision;
    if (!isNonNegativeInteger(intentRevision)) reasons.push('intentRevision must be a non-negative integer');
    const requestId = body.requestId;
    if (!isBoundedId(requestId)) reasons.push('requestId must be a non-empty string of at most 200 characters');
    const planId = body.planId;
    if (!isBoundedId(planId)) reasons.push('planId must be a non-empty string of at most 200 characters');
    if (body.commandId !== undefined && !isNonNegativeInteger(body.commandId)) {
      reasons.push('commandId must be a non-negative integer');
    }
    if (body.expiresAt !== undefined && !isNonNegativeInteger(body.expiresAt)) {
      reasons.push('expiresAt must be a non-negative integer');
    }
    const hasRootFailure = body.rootFailureId !== undefined;
    const hasRecoveryAttempt = body.recoveryAttempt !== undefined;
    if (hasRootFailure !== hasRecoveryAttempt) {
      reasons.push('rootFailureId and recoveryAttempt must be supplied together');
    }
    if (hasRootFailure && !isBoundedId(body.rootFailureId)) {
      reasons.push('rootFailureId must be a non-empty string of at most 200 characters');
    }
    if (hasRecoveryAttempt && body.recoveryAttempt !== 1) {
      reasons.push('recoveryAttempt must be exactly 1');
    }

    const steps: ParsedStep[] = [];
    const rawSteps = body.steps;
    if (!Array.isArray(rawSteps)) {
      reasons.push('steps must be an array of 1..4 steps');
    } else if (rawSteps.length < 1 || rawSteps.length > 4) {
      reasons.push(
        rawSteps.length === 0 ? 'steps must contain 1..4 entries' : 'at most four steps may be accepted atomically',
      );
    } else {
      for (let index = 0; index < rawSteps.length; index += 1) {
        const rawStep = rawSteps[index];
        if (!isPlainObject(rawStep)) {
          reasons.push(`step ${index} must be an object`);
          continue;
        }
        for (const key of Object.keys(rawStep)) {
          if (!STEP_KEYS.has(key)) reasons.push(`step ${index}: unexpected field ${key}`);
        }
        const taskId = rawStep.taskId;
        const skillId = rawStep.skillId;
        const params = rawStep.params;
        if (!isBoundedId(taskId)) {
          reasons.push(`step ${index}: taskId must be a non-empty string of at most 200 characters`);
        }
        if (!isBoundedId(skillId)) {
          reasons.push(`step ${index}: skillId must be a non-empty string of at most 200 characters`);
        }
        if (!isPlainObject(params)) {
          reasons.push(`step ${index}: params must be a JSON object`);
        }
        let timeoutMs: number | undefined;
        if (rawStep.timeoutMs !== undefined) {
          const value = rawStep.timeoutMs;
          if (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > MAX_STEP_TIMEOUT_MS) {
            reasons.push(`step ${index}: timeoutMs must be an integer in 1..${MAX_STEP_TIMEOUT_MS}`);
          } else {
            timeoutMs = value;
          }
        }
        let reason: string | undefined;
        if (rawStep.reason !== undefined) {
          if (typeof rawStep.reason !== 'string' || rawStep.reason.length > MAX_PLAN_STEP_REASON) {
            reasons.push(`step ${index}: reason must be a string of at most ${MAX_PLAN_STEP_REASON} characters`);
          } else {
            reason = rawStep.reason;
          }
        }
        if (isBoundedId(taskId) && isBoundedId(skillId) && isPlainObject(params)) {
          const step: ParsedStep = { taskId, skillId, params: cloneParams(params) };
          if (timeoutMs !== undefined) step.timeoutMs = timeoutMs;
          if (reason !== undefined) step.reason = reason;
          steps.push(step);
        }
      }
    }
    // Task ids are checked for uniqueness inline; a re-check here catches the
    // case where an invalid step was skipped above.
    const unique = new Set<string>();
    for (const step of steps) {
      if (unique.has(step.taskId)) reasons.push(`duplicate taskId ${step.taskId}`);
      unique.add(step.taskId);
    }

    if (reasons.length > 0) return { ok: false, reasons };
    const value: ParsedPlanRequest = {
      sessionId: sessionId as string,
      intentRevision: intentRevision as number,
      requestId: requestId as string,
      planId: planId as string,
      steps,
    };
    if (typeof body.commandId === 'number') value.commandId = body.commandId;
    if (typeof body.expiresAt === 'number') value.expiresAt = body.expiresAt;
    if (typeof body.rootFailureId === 'string') value.rootFailureId = body.rootFailureId;
    return { ok: true, value };
  }

  // -------------------------------------------------------------------------
  // Execution
  // -------------------------------------------------------------------------

  private async runPlan(planId: string): Promise<void> {
    const initial = this.ledger.get(planId);
    if (!initial) return;
    const total = initial.steps.length;
    try {
      for (let index = 0; index < total; index += 1) {
        const record = this.ledger.get(planId);
        if (!record) return;
        if (record.status === 'cancelled' || record.status === 'done' || record.status === 'failed') return;
        if (index === 0) this.ledger.update(planId, (current) => { current.status = 'running'; });
        this.ledger.update(planId, (current) => {
          const step = current.steps[index];
          if (step) step.status = 'running';
        });
        const result = await this.runStepWithReflexResume(planId, record, index);
        const latest = this.ledger.get(planId);
        if (!latest) return;
        const cancelledMeanwhile = latest.status === 'cancelled';
        this.ledger.update(planId, (current) => {
          const step = current.steps[index];
          if (step) {
            step.status = result.status;
            step.result = result;
          }
        });
        if (result.status !== 'success') {
          if (cancelledMeanwhile) return;
          this.failPlan(planId, index, result);
          return;
        }
      }
      const latest = this.ledger.get(planId);
      if (!latest || latest.status === 'cancelled' || latest.status === 'done' || latest.status === 'failed') return;
      this.ledger.update(planId, (current) => { current.status = 'done'; });
      this.emitPlanEnd(planId, 'done');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.log('plan execution failed unexpectedly', { planId, error: message });
      const latest = this.ledger.get(planId);
      if (latest && latest.status !== 'cancelled' && latest.status !== 'done' && latest.status !== 'failed') {
        this.ledger.update(planId, (current) => {
          current.status = 'failed';
          for (let index = 0; index < current.steps.length; index += 1) {
            const step = current.steps[index];
            if (step && step.status === 'pending') {
              step.status = 'cancelled';
              step.result = {
                taskId: step.taskId,
                skillId: step.skillId,
                status: 'cancelled',
                durationMs: 0,
                effectState: 'known',
                reason: `plan execution error: ${message}`,
                planId,
                stepIndex: index,
              };
            }
          }
        });
        this.emitPlanEnd(planId, 'failed');
      }
    }
  }

  private async waitForReflexClear(planId: string, record: PlanRecord): Promise<boolean> {
    const deadline = this.now() + 20_000;
    while (this.now() < deadline) {
      const latest = this.ledger.get(planId);
      if (!latest || latest.status === 'cancelled') return false;
      if (
        this.scheduler.sessionId() !== record.sessionId ||
        this.scheduler.intentRevision() !== record.intentRevision
      ) {
        return false;
      }
      const state = this.scheduler.state();
      if (state.state === 'fault') return false;
      if (state.state === 'idle' && state.current === null && state.queueDepth === 0) {
        return true;
      }
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 100);
        timer.unref?.();
      });
    }
    return false;
  }

  private async runStepWithReflexResume(planId: string, record: PlanRecord, index: number): Promise<TaskResult> {
    const step = record.steps[index];
    if (!step) {
      return this.runStepAttempt(planId, record, index, `missing-${index}`, {});
    }
    const maxResumes = 3;
    let params = { ...step.params };
    let accumulatedCount = 0;
    let totalDurationMs = 0;
    const countMetricKey =
      step.skillId === 'collect_blocks'
        ? 'collected'
        : step.skillId === 'mine_blocks'
          ? 'mined'
          : step.skillId === 'attack_mob'
            ? 'killed'
            : null;

    for (let attempt = 0; attempt <= maxResumes; attempt += 1) {
      const taskId = attempt === 0 ? step.taskId : `${step.taskId}-r${attempt}`;
      const result = await this.runStepAttempt(planId, record, index, taskId, params);
      totalDurationMs += result.durationMs;

      const stepDone =
        countMetricKey != null
          ? Math.max(0, Math.floor(Number(result.metrics?.[countMetricKey] ?? result.data?.[countMetricKey] ?? 0)))
          : 0;

      if (result.status === 'success') {
        if (attempt === 0) return result;
        const mergedMetrics = { ...(result.metrics ?? {}) };
        const mergedData = result.data ? { ...result.data } : undefined;
        if (countMetricKey) {
          const totalCount = accumulatedCount + stepDone;
          mergedMetrics[countMetricKey] = totalCount;
          if (mergedData) mergedData[countMetricKey] = totalCount;
        }
        return {
          ...result,
          taskId: step.taskId,
          durationMs: totalDurationMs,
          metrics: mergedMetrics,
          ...(mergedData ? { data: mergedData } : {}),
        };
      }

      const preemptedByReflex =
        result.status === 'preempted' &&
        typeof result.reason === 'string' &&
        result.reason.includes('preempted by reflex') &&
        result.effectState !== 'unknown';
      if (!preemptedByReflex || attempt >= maxResumes) {
        return attempt === 0 ? result : { ...result, taskId: step.taskId, durationMs: totalDurationMs };
      }

      if (countMetricKey && typeof params.count === 'number' && Number.isFinite(params.count)) {
        accumulatedCount += stepDone;
        const remaining = Math.max(0, Math.floor(params.count) - stepDone);
        if (remaining <= 0) {
          const mergedMetrics = { ...(result.metrics ?? {}), [countMetricKey]: accumulatedCount };
          const mergedData = { ...(result.data ?? {}), [countMetricKey]: accumulatedCount };
          return {
            ...result,
            taskId: step.taskId,
            status: 'success',
            durationMs: totalDurationMs,
            metrics: mergedMetrics,
            data: mergedData,
          };
        }
        params = { ...params, count: remaining };
      }

      this.log('plan step preempted by reflex; waiting to resume', {
        planId,
        stepIndex: index,
        skillId: step.skillId,
        attempt: attempt + 1,
        params,
      });
      const cleared = await this.waitForReflexClear(planId, record);
      if (!cleared) {
        return { ...result, taskId: step.taskId, durationMs: totalDurationMs };
      }
      // Brief settle window so pathfinder stop/water-exit state finishes clearing
      // before restarting movement skills like `go_to_host`.
      await new Promise((resolve) => setTimeout(resolve, 300));
    }

    return this.runStepAttempt(planId, record, index, step.taskId, params);
  }

  private runStepAttempt(
    planId: string,
    record: PlanRecord,
    index: number,
    taskId: string,
    params: Record<string, unknown>,
  ): Promise<TaskResult> {
    const step = record.steps[index];
    if (!step) {
      return Promise.resolve({
        taskId: `missing-${index}`,
        skillId: 'unknown',
        status: 'unavailable',
        durationMs: 0,
        effectState: 'known',
        reason: 'plan step is missing',
        planId,
        stepIndex: index,
      });
    }
    const meta = this.stepMeta.get(planId)?.[index];
    return new Promise<TaskResult>((resolve) => {
      this.stepResolvers.set(taskId, resolve);
      const submission: TaskSubmission = {
        taskId,
        skillId: step.skillId,
        params: { ...params },
        priority: record.priority,
        origin: 'plan',
        planId,
        stepIndex: index,
        sessionId: record.sessionId,
        intentRevision: record.intentRevision,
      };
      if (meta?.timeoutMs !== undefined) submission.timeoutMs = meta.timeoutMs;
      const outcome = this.scheduler.submitPlanStep(submission);
      if (!outcome.accepted) {
        this.stepResolvers.delete(taskId);
        resolve({
          taskId,
          skillId: step.skillId,
          status: outcome.status,
          durationMs: 0,
          effectState: 'known',
          reason: outcome.reasons.join('; '),
          planId,
          stepIndex: index,
        });
      }
    });
  }

  private handleTaskEnd(result: TaskResult): void {
    if (!result || typeof result.taskId !== 'string') return;
    const resolver = this.stepResolvers.get(result.taskId);
    if (!resolver) return;
    this.stepResolvers.delete(result.taskId);
    resolver(result);
  }

  private failPlan(planId: string, failedIndex: number, failedResult: TaskResult): void {
    this.ledger.update(planId, (current) => {
      current.status = 'failed';
      for (let index = failedIndex + 1; index < current.steps.length; index += 1) {
        const step = current.steps[index];
        if (!step) continue;
        if (step.status !== 'pending' && step.status !== 'running') continue;
        step.status = 'cancelled';
        step.result = {
          taskId: step.taskId,
          skillId: step.skillId,
          status: 'cancelled',
          durationMs: 0,
          effectState: 'known',
          reason: `plan aborted after step ${failedIndex} ${failedResult.status}`,
          planId,
          stepIndex: index,
        };
      }
    });
    this.emitPlanEnd(planId, 'failed');
  }

  private emitPlanEnd(planId: string, status: PlanStatus): void {
    if (this.planEndNotified.has(planId)) return;
    this.planEndNotified.add(planId);
    this.stepMeta.delete(planId);
    try {
      this.scheduler.notePlanEnd(planId, status);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.log('notePlanEnd failed', { planId, error: message });
    }
  }

  private log(message: string, extra?: object): void {
    try {
      this.deps.log?.(message, extra);
    } catch {
      // Scheduling must not break because a logger failed.
    }
  }
}
