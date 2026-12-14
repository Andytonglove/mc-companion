/**
 * Loopback JSON HTTP bridge for the Python planner (protocol v1).
 *
 * Routes and semantics are pinned by AGENT_REPRODUCTION_SPEC.md section 6 and
 * docs/INTERFACES.md. This module owns HTTP only: it validates requests, maps
 * outcomes produced by `TaskScheduler` / `PlanExecutor` / `CommandLog` to
 * status codes, and never assigns priority, executes skills or fakes results.
 *
 * Safety rules:
 *  - loopback bind only; no CORS wildcard, no redirects;
 *  - JSON object bodies, 64 KiB cap, 400/413/404/500 mapping;
 *  - uncaught errors never leak stack traces to the client;
 *  - `/health` exposes `state` and `faults` so callers never trust `ok` alone.
 */
import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type {
  CancelOutcome,
  CommandPage,
  CommandRecord,
  CompanionSignal,
  EventPage,
  FaultInfo,
  Observation,
  PlanAcceptOutcome,
  PlanRecord,
  SchedulerPort,
  SkillContext,
  SkillDefinition,
  SkillDiagnosis,
  SkillSummary,
  TaskResult,
  TaskSubmission,
} from '../core/types.js';
import { PRIORITY } from '../core/types.js';
import { compileParams, stripNamespace } from '../skills/params.js';
import {
  countMap,
  createRecipeProvider,
  isCraftableItem,
  maxRequestCount,
  planCrafting,
  recipeVariants,
} from '../skills/craftingSupport.js';
import { findCraftingTables } from '../skills/craftingTable.js';
import {
  BodyError,
  MAX_BODY_BYTES,
  MAX_IDEMPOTENCY_ENTRIES,
  SCHEMA_VERSION,
  canonicalStringify,
  errorBody,
  parseNonNegativeInt,
  readJsonBody,
  validateAckRequest,
  validateBindings,
  validateCancelRequest,
  validateClaimRequest,
  validatePlanRequest,
  validatePlanSemantics,
  validateSayRequest,
  validateTaskRequest,
  type PlanSemanticsOptions,
} from './protocol.js';

// ---------------------------------------------------------------------------
// Ports and dependency types
// ---------------------------------------------------------------------------

/** Capability handshake advertised by `/health` (spec 6.1). */
export const BRIDGE_CAPABILITIES = ['plans', 'command-claims'] as const;

/** Structural port implemented by `core/commands.ts` `CommandLog`. */
export interface ClaimOutcomeLike {
  ok: boolean;
  duplicate: boolean;
  command?: CommandRecord;
  code?: string;
  reasons: string[];
}

export interface AckOutcomeLike {
  ok: boolean;
  duplicate: boolean;
  command?: CommandRecord;
  code?: string;
  reasons: string[];
}

export interface AckRequestLike {
  sessionId: string;
  intentRevision: number;
  requestId: string;
  status: 'no_plan' | 'failed' | 'done';
  detail?: string;
}

export interface CommandLogPort {
  page(opts: { after: number; waitMs: number; pending?: boolean }): Promise<CommandPage>;
  claim(
    commandId: number,
    req: { requestId: string; sessionId: string; intentRevision: number },
  ): ClaimOutcomeLike;
  ack(commandId: number, req: AckRequestLike): AckOutcomeLike;
  markDone(commandId: number, detail?: string): void;
  markFailed(commandId: number, detail?: string): void;
  size?(): number;
}

/** Structural port implemented by `core/plans.ts` `PlanExecutor`. */
export interface PlanExecutorPort {
  accept(body: unknown): PlanAcceptOutcome;
  get(planId: string): PlanRecord | null;
  cancel(planId: string, reason?: string): { ok: boolean; reasons: string[] };
}

/** Read-only view of `TaskLedger` for `/tasks/:id` 202 vs 410 vs 404. */
export interface TaskLedgerView {
  lookup(taskId: string): { state: 'known' | 'expired' | 'unknown'; result?: TaskResult };
}

export interface SayOutcome {
  ok: boolean;
  duplicate?: boolean;
  code?: string;
  reasons?: string[];
}

export interface VoiceInputRequest {
  text: string;
  sender?: string;
  echoToChat?: boolean;
}

export interface VoiceInputOutcome {
  ok: boolean;
  sender: string;
  text: string;
  lang?: string;
  code?: string;
  reasons?: string[];
}

export interface BotReplyEntry {
  seq: number;
  ts: number;
  text: string;
  lang: string;
}

export interface BridgeDeps {
  host: string;
  port: number;
  scheduler: SchedulerPort;
  plans: PlanExecutorPort;
  commands: CommandLogPort;
  observation: () => Observation;
  skills: () => SkillDefinition<any>[];
  say: (text: string, messageId?: string) => Promise<SayOutcome>;
  /** Optional voice-to-text command injection for `POST /voice`. */
  voiceInput?: (req: VoiceInputRequest) => Promise<VoiceInputOutcome> | VoiceInputOutcome;
  /** Optional outgoing bot chat ring for `GET /bot-replies` (used by TTS clients). */
  botReplies?: (after: number, limit?: number) => { replies: BotReplyEntry[]; nextCursor: number };
  /** Optional when `scheduler.sessionId()` is authoritative. */
  sessionId?: () => string;
  /** Defaults to `scheduler.state().faults`. */
  faults?: () => FaultInfo[];
  metrics?: { snapshot(): Record<string, number> };
  telemetry?: { counts(): Record<string, number> };
  /** When provided, `/tasks/:id` distinguishes expired from in-flight. */
  ledger?: TaskLedgerView;
  /** Context for `preconditions` in `/skills?all=1` and `/candidates`. */
  skillContext?: () => SkillContext;
  /** Fallback `hostPlayer` when no `skillContext` factory is supplied. */
  hostPlayer?: string;
  /** Optional HostTracker signal stream for `GET /signals`. */
  signals?: (after: number, limit?: number) => { signals: CompanionSignal[]; nextCursor: number };
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

export interface PlannerBridge {
  listen(): Promise<{ host: string; port: number; url: string }>;
  close(): Promise<void>;
  url(): string;
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '::ffff:127.0.0.1']);

function isLoopbackHost(host: string): boolean {
  const bare = host.trim().toLowerCase();
  return LOOPBACK_HOSTS.has(bare) || bare === '127.0.0.2' || bare === '::ffff:127.0.0.2';
}

const SAFE_OBJECT = { type: 'object', additionalProperties: true } as const;

function summaryOf(skill: SkillDefinition<any>): SkillSummary {
  const summary: SkillSummary = {
    id: skill.id,
    title: skill.title,
    description: skill.description,
    interruptible: skill.interruptible,
    maxRuntimeMs: skill.maxRuntimeMs,
  };
  if (skill.paramsSchema) summary.paramsSchema = skill.paramsSchema;
  if (skill.estimatedMs != null) summary.estimatedMs = skill.estimatedMs;
  if (skill.cleanupMs != null) summary.cleanupMs = skill.cleanupMs;
  return summary;
}

function decodeSegment(segment: string): string | null {
  try {
    return decodeURIComponent(segment);
  } catch {
    return null;
  }
}

/** `{status, body}` pair used internally so handlers stay transport-agnostic. */
interface Reply {
  status: number;
  body: unknown;
}

function ok(status: number, body: Record<string, unknown>): Reply {
  return { status, body: { schemaVersion: SCHEMA_VERSION, ...body } };
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

class HttpPlannerBridge implements PlannerBridge {
  private readonly deps: BridgeDeps;
  /** Identifies this bridge process; a restart changes it (ids/cursor reset). */
  private readonly bridgeEpoch = randomUUID();
  private server: Server | null = null;
  private listening: { host: string; port: number } | null = null;
  /** `/task` idempotency index: taskId -> fingerprint of skillId+bound params. */
  private readonly taskIndex = new Map<string, { fingerprint: string; acceptedAt: number }>();
  /** Every taskId this bridge has submitted (or accepted as a plan step). */
  private readonly knownTasks = new Set<string>();
  /** `/say` messageId de-dupe index. */
  private readonly sayIndex = new Map<
    string,
    { text: string; sessionId?: string; intentRevision?: number }
  >();

  constructor(deps: BridgeDeps) {
    this.deps = deps;
  }

  // -- lifecycle ----------------------------------------------------------

  listen(): Promise<{ host: string; port: number; url: string }> {
    if (!isLoopbackHost(this.deps.host)) {
      return Promise.reject(
        new Error(`refusing to bind non-loopback host ${JSON.stringify(this.deps.host)}`),
      );
    }
    if (this.server != null && this.listening != null) {
      return Promise.resolve({ ...this.listening, url: this.url() });
    }
    const server = createServer((req, res) => {
      void this.handle(req, res);
    });
    this.server = server;
    return new Promise((resolve, reject) => {
      const onError = (error: Error): void => {
        server.off('listening', onListening);
        this.server = null;
        reject(error);
      };
      const onListening = (): void => {
        server.off('error', onError);
        // A post-listen server error must not crash the executor with an
        // unhandled 'error' event; log it and keep the listener attached.
        server.on('error', (error: Error) => {
          this.log('bridge server error', { error: error.message });
        });
        const address = server.address() as AddressInfo | string | null;
        if (address == null || typeof address === 'string') {
          this.server = null;
          reject(new Error('bridge did not bind a TCP port'));
          return;
        }
        this.listening = { host: this.deps.host, port: address.port };
        resolve({ host: this.deps.host, port: address.port, url: this.url() });
      };
      server.once('error', onError);
      server.once('listening', onListening);
      server.listen({ host: this.deps.host, port: this.deps.port });
    });
  }

  async close(): Promise<void> {
    const server = this.server;
    this.server = null;
    this.listening = null;
    if (server == null) return;
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        server.closeAllConnections();
        resolve();
      }, 2000);
      if (typeof timer.unref === 'function') timer.unref();
      server.close(() => {
        clearTimeout(timer);
        resolve();
      });
      server.closeIdleConnections();
    });
  }

  url(): string {
    if (this.listening == null) return '';
    const host = this.listening.host.includes(':')
      ? `[${this.listening.host}]`
      : this.listening.host;
    return `http://${host}:${this.listening.port}`;
  }

  // -- request dispatch ---------------------------------------------------

  private async handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    try {
      const reply = await this.route(req);
      this.send(res, reply.status, reply.body);
    } catch (error) {
      if (error instanceof BodyError) {
        this.send(res, error.status, errorBody(error.code, [error.message]));
        return;
      }
      this.log('bridge request failed', {
        path: req.url ?? '',
        method: req.method ?? '',
        error: error instanceof Error ? error.message : String(error),
      });
      this.send(res, 500, errorBody('internal', ['internal error']));
    }
  }

  private async route(req: IncomingMessage): Promise<Reply> {
    const method = (req.method ?? 'GET').toUpperCase();
    const url = new URL(req.url ?? '/', 'http://localhost');
    const rawSegments = url.pathname.split('/').filter((segment) => segment.length > 0);
    const segments: string[] = [];
    for (const segment of rawSegments) {
      const decoded = decodeSegment(segment);
      if (decoded == null) return this.notFound();
      segments.push(decoded);
    }
    const head = segments[0];
    const second = segments[1];

    if (segments.length === 1 && head != null) {
      if (method === 'GET') {
        switch (head) {
          case 'health':
            return this.handleHealth();
          case 'observation':
            return { status: 200, body: this.deps.observation() };
          case 'state':
            return this.handleState();
          case 'skills':
            return this.handleSkills(url);
          case 'candidates':
            return this.handleCandidates(req, url, false);
          case 'commands':
            return this.handleCommands(url);
          case 'events':
            return this.handleEvents(url);
          case 'signals':
            return this.handleSignals(url);
          case 'bot-replies':
            return this.handleBotReplies(url);
          case 'craft-check':
            return this.handleCraftCheck(url);
          default:
            return this.notFound();
        }
      }
      if (method === 'POST') {
        switch (head) {
          case 'plans':
            return this.handlePlanSubmit(req);
          case 'task':
            return this.handleTaskSubmit(req);
          case 'proactive':
            return this.handleProactiveSubmit(req);
          case 'cancel':
            return this.handleCancel(req);
          case 'say':
            return this.handleSay(req);
          case 'voice':
            return this.handleVoice(req);
          case 'candidates':
            return this.handleCandidates(req, url, true);
          default:
            return this.notFound();
        }
      }
      return this.notFound();
    }

    if (segments.length === 2 && head != null && second != null) {
      if (head === 'fault' && second === 'clear' && method === 'POST') {
        return this.handleFaultClear(req);
      }
      if (head === 'plans' && method === 'GET') {
        return this.handlePlanGet(second);
      }
      if (head === 'tasks' && method === 'GET') {
        return this.handleTaskGet(second);
      }
      return this.notFound();
    }

    if (segments.length === 3 && head === 'commands' && method === 'POST' && second != null) {
      const commandId = parseNonNegativeInt(second);
      if (commandId == null) return this.notFound();
      const action = segments[2];
      if (action === 'claim') return this.handleClaim(req, commandId);
      if (action === 'ack') return this.handleAck(req, commandId);
    }

    return this.notFound();
  }

  private notFound(): Reply {
    return {
      status: 404,
      body: {
        ...errorBody('not_found', ['unknown route']),
        error: 'not found',
      },
    };
  }

  // -- health / state / catalogue ----------------------------------------

  private handleHealth(): Reply {
    const state = this.deps.scheduler.state();
    return {
      status: 200,
      body: {
        ok: true,
        schemaVersion: SCHEMA_VERSION,
        capabilities: [...BRIDGE_CAPABILITIES],
        sessionId: this.liveSessionId(),
        intentRevision: this.deps.scheduler.intentRevision(),
        bridgeEpoch: this.bridgeEpoch,
        state: state.state,
        faults: this.faults(),
      },
    };
  }

  private handleState(): Reply {
    const state = this.deps.scheduler.state();
    const metrics = { ...state.metrics, ...(this.deps.metrics?.snapshot() ?? {}) };
    const body: Record<string, unknown> = { schemaVersion: SCHEMA_VERSION, ...state, metrics };
    if (this.deps.telemetry) body.telemetryCounts = this.deps.telemetry.counts();
    return { status: 200, body };
  }

  private handleSkills(url: URL): Reply {
    const all = url.searchParams.get('all');
    const includeDiagnoses = all === '1' || all === 'true';
    const skills = this.deps.skills();
    const summaries = skills.map((skill) => summaryOf(skill));
    if (!includeDiagnoses) {
      return ok(200, { skills: summaries, count: summaries.length });
    }
    const ctx = this.skillContext();
    const diagnoses = skills.map((skill) => this.diagnoseSkill(ctx, skill));
    return ok(200, { skills: summaries, count: summaries.length, diagnoses });
  }

  private handleCraftCheck(url: URL): Reply {
    const rawItem = (url.searchParams.get('item') ?? '').trim();
    const item = stripNamespace(rawItem);
    if (!item || !/^[a-z0-9_]{1,128}$/.test(item)) {
      return { status: 400, body: errorBody('invalid_item', ['query param item is required']) };
    }
    const rawCount = url.searchParams.get('count');
    let count = 1;
    if (rawCount !== null && rawCount.trim() !== '') {
      const parsed = Number(rawCount);
      if (!Number.isInteger(parsed) || parsed < 1 || parsed > 256) {
        return { status: 400, body: errorBody('invalid_count', ['count must be an integer in 1..256']) };
      }
      count = parsed;
    }
    const ctx = this.skillContext();
    const bot = ctx.bot;
    const craftable = isCraftableItem(item);
    const clampedCount = Math.min(count, maxRequestCount(item));
    const hasNearbyTable = findCraftingTables(bot, 6).length > 0;
    const variants = recipeVariants(bot, item);
    const recipes = createRecipeProvider(bot);
    const plan = planCrafting({
      item,
      count: clampedCount,
      stock: countMap(bot),
      recipes,
      hasNearbyTable,
    });
    return ok(200, {
      item,
      count: clampedCount,
      craftable,
      canCraftNow: plan.ok,
      needsTable: plan.ok ? plan.needsTable : variants.some((v) => v.requiresTable),
      hasNearbyTable,
      reason: plan.ok ? 'ok' : plan.reason,
      shortages: plan.ok ? [] : plan.shortages,
      consumed: plan.ok ? plan.consumed : [],
      recipes: variants.slice(0, 4).map((v) => ({
        resultCount: v.resultCount,
        requiresTable: v.requiresTable,
        ingredients: v.ingredients,
      })),
    });
  }

  private diagnoseSkill(ctx: SkillContext, skill: SkillDefinition<any>): SkillDiagnosis {
    try {
      const binder = compileParams(skill.paramsSchema ?? (SAFE_OBJECT as Record<string, unknown>));
      const bound = binder({});
      const params = bound.ok ? bound.value : {};
      const result = skill.preconditions(ctx, params as any);
      return { skillId: skill.id, ok: result.ok, reasons: result.reasons ?? [] };
    } catch (error) {
      return {
        skillId: skill.id,
        ok: false,
        reasons: [`precondition error: ${error instanceof Error ? error.message : String(error)}`],
      };
    }
  }

  private async handleCandidates(req: IncomingMessage, url: URL, isPost: boolean): Promise<Reply> {
    let bindings: Record<string, Record<string, unknown>> | null = null;
    if (isPost) {
      const body = await readJsonBody(req, MAX_BODY_BYTES);
      const parsed = validateBindings(body);
      if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };
      bindings = parsed.value.bindings;
    }
    void url;
    const skills = this.deps.skills();
    const byId = new Map(skills.map((skill) => [skill.id, skill]));
    const ctx = this.skillContext();
    const candidates: Record<string, unknown>[] = [];
    const rejected: Record<string, unknown>[] = [];
    const requested: Array<[string, Record<string, unknown>]> = bindings
      ? Object.entries(bindings)
      : skills.map((skill) => [skill.id, {}]);

    for (const [skillId, rawParams] of requested) {
      const skill = byId.get(skillId);
      if (!skill) {
        rejected.push({ skillId, reasons: [`unknown skill: ${skillId}`] });
        continue;
      }
      const binder = compileParams(
        skill.paramsSchema ?? (SAFE_OBJECT as Record<string, unknown>),
      );
      const bound = binder(rawParams);
      if (!bound.ok) {
        rejected.push({ skillId, reasons: bound.reasons });
        continue;
      }
      let pre;
      try {
        pre = skill.preconditions(ctx, bound.value as any);
      } catch (error) {
        pre = {
          ok: false,
          reasons: [`precondition error: ${error instanceof Error ? error.message : String(error)}`],
        };
      }
      candidates.push({
        skillId,
        label: skillId,
        title: skill.title,
        description: skill.description,
        params: bound.value,
        ok: pre.ok,
        reasons: pre.reasons ?? [],
        estimatedMs: skill.estimatedMs,
        interruptible: skill.interruptible,
        maxRuntimeMs: skill.maxRuntimeMs,
        source: 'node',
      });
    }

    const diagnoses = skills.map((skill) => this.diagnoseSkill(ctx, skill));
    return ok(200, { candidates, rejected, diagnoses, source: 'node' });
  }

  // -- commands -----------------------------------------------------------

  private async handleCommands(url: URL): Promise<Reply> {
    const afterRaw = url.searchParams.get('after');
    let after = 0;
    if (afterRaw != null) {
      const parsed = parseNonNegativeInt(afterRaw);
      if (parsed == null) {
        return {
          status: 400,
          body: errorBody('invalid', ['after must be a safe non-negative integer']),
        };
      }
      after = parsed;
    }
    let waitMs = 0;
    const waitRaw = url.searchParams.get('waitMs');
    if (waitRaw != null) {
      const parsed = parseNonNegativeInt(waitRaw);
      if (parsed == null || parsed > 1000) {
        return {
          status: 400,
          body: errorBody('invalid', ['waitMs must be an integer 0..1000']),
        };
      }
      waitMs = parsed;
    }
    const pendingRaw = url.searchParams.get('pending');
    const pending = pendingRaw === '1' || pendingRaw === 'true';
    const page: CommandPage = await this.deps.commands.page({
      after,
      waitMs,
      ...(pending ? { pending: true } : {}),
    });
    // The live identity is authoritative on the scheduler; the page's copy is
    // only a convenience and may be stale/empty when a `CommandLog` was built
    // without identity getters (Python rejects an empty command-page session).
    return ok(200, {
      commands: page.commands,
      nextCursor: page.nextCursor,
      gap: page.gap,
      bridgeEpoch: this.bridgeEpoch,
      sessionId: this.liveSessionId(),
      intentRevision: this.deps.scheduler.intentRevision(),
    });
  }

  private async handleClaim(req: IncomingMessage, commandId: number): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateClaimRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };
    const outcome = this.deps.commands.claim(commandId, parsed.value);
    if (!outcome.ok || outcome.command == null) {
      const status = outcome.code === 'unknown' ? 404 : 409;
      return {
        status,
        body: {
          ...errorBody(outcome.code ?? 'conflict', outcome.reasons),
          error: outcome.code ?? 'conflict',
          duplicate: outcome.duplicate,
          ...(outcome.command != null ? { command: outcome.command } : {}),
        },
      };
    }
    return ok(200, {
      ...outcome.command,
      command: outcome.command,
      duplicate: outcome.duplicate,
    });
  }

  private async handleAck(req: IncomingMessage, commandId: number): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateAckRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };
    const outcome = this.deps.commands.ack(commandId, parsed.value as AckRequestLike);
    if (!outcome.ok || outcome.command == null) {
      const status = outcome.code === 'unknown' ? 404 : 409;
      return {
        status,
        body: {
          ...errorBody(outcome.code ?? 'conflict', outcome.reasons),
          error: outcome.code ?? 'conflict',
          duplicate: outcome.duplicate,
          ...(outcome.command != null ? { command: outcome.command } : {}),
        },
      };
    }
    return ok(200, {
      ...outcome.command,
      command: outcome.command,
      duplicate: outcome.duplicate,
    });
  }

  // -- plans --------------------------------------------------------------

  private async handlePlanSubmit(req: IncomingMessage): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const schema = validatePlanRequest(body);
    if (!schema.ok) return { status: 400, body: errorBody('invalid', schema.reasons) };

    const skills = this.deps.skills();
    const byId = new Map(skills.map((skill) => [skill.id, skill]));
    const semantics = validatePlanSemantics(body, this.semanticsOptions(skills, byId));
    if (!semantics.ok) return { status: 400, body: errorBody('invalid', semantics.reasons) };

    const outcome = this.deps.plans.accept(body);
    if (!outcome.ok) {
      const status =
        outcome.code === 'capacity' ? 503 : outcome.code === 'invalid' ? 400 : 409;
      return {
        status,
        body: { ...errorBody(outcome.code, outcome.reasons), error: outcome.code },
      };
    }
    const plan: PlanRecord = outcome.plan;
    this.rememberPlan(plan);
    return {
      status: outcome.duplicate ? 200 : 202,
      body: {
        ...plan,
        duplicate: outcome.duplicate,
        enforced: { priority: plan.priority, origin: 'plan' },
      },
    };
  }

  private semanticsOptions(
    skills: SkillDefinition<any>[],
    byId: Map<string, SkillDefinition<any>>,
  ): PlanSemanticsOptions {
    return {
      skills: skills.map((skill) => skill.id),
      bindParams: (skillId, params) => {
        const skill = byId.get(skillId);
        if (!skill) return { ok: false, reasons: ['unknown skill'] };
        const binder = compileParams(
          skill.paramsSchema ?? (SAFE_OBJECT as Record<string, unknown>),
        );
        return binder(params);
      },
    };
  }

  private rememberPlan(plan: PlanRecord): void {
    for (const step of plan.steps) {
      this.knownTasks.add(step.taskId);
      if (this.knownTasks.size > MAX_IDEMPOTENCY_ENTRIES * 2) {
        // Bounded housekeeping only: identities are never re-executed, the set
        // merely stops being a reliable "in-flight" hint past the cap.
        const first = this.knownTasks.values().next();
        if (!first.done) this.knownTasks.delete(first.value);
      }
    }
  }

  private handlePlanGet(planId: string): Reply {
    const plan = this.deps.plans.get(planId);
    if (plan != null) return { status: 200, body: plan };
    return {
      status: 200,
      body: {
        schemaVersion: SCHEMA_VERSION,
        planId,
        status: 'unknown',
        steps: [],
        revision: 0,
      },
    };
  }

  // -- tasks --------------------------------------------------------------

  private async handleTaskSubmit(req: IncomingMessage): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateTaskRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };

    const skill = this.deps.skills().find((entry) => entry.id === parsed.value.skillId);
    if (!skill) {
      return {
        status: 400,
        body: errorBody('invalid', [`unknown skill: ${parsed.value.skillId}`]),
      };
    }
    const binder = compileParams(skill.paramsSchema ?? (SAFE_OBJECT as Record<string, unknown>));
    const bound = binder(parsed.value.params ?? {});
    if (!bound.ok) return { status: 400, body: errorBody('invalid', bound.reasons) };

    const fingerprint = canonicalStringify({
      skillId: parsed.value.skillId,
      params: bound.value,
    });
    const existing = this.taskIndex.get(parsed.value.taskId);
    if (existing != null) {
      if (existing.fingerprint !== fingerprint) {
        return {
          status: 409,
          body: {
            ...errorBody('conflict', [
              `taskId ${parsed.value.taskId} was already used with different content`,
            ]),
            error: 'conflict',
          },
        };
      }
      const lookup = this.taskLookup(parsed.value.taskId);
      if (lookup.result) {
        return {
          status: 200,
          body: {
            schemaVersion: SCHEMA_VERSION,
            taskId: parsed.value.taskId,
            duplicate: true,
            result: lookup.result,
          },
        };
      }
      const state =
        lookup.state === 'expired'
          ? 'expired'
          : lookup.state === 'known'
            ? 'in_flight'
            : 'unknown';
      return {
        status: 200,
        body: {
          schemaVersion: SCHEMA_VERSION,
          taskId: parsed.value.taskId,
          duplicate: true,
          state,
        },
      };
    }

    if (this.taskIndex.size >= MAX_IDEMPOTENCY_ENTRIES) {
      return {
        status: 503,
        body: errorBody('capacity', ['task idempotency index is full']),
      };
    }

    const submission: TaskSubmission = {
      taskId: parsed.value.taskId,
      skillId: parsed.value.skillId,
      params: bound.value,
      priority: PRIORITY.Plan,
      origin: 'plan',
    };
    if (parsed.value.timeoutMs != null) submission.timeoutMs = parsed.value.timeoutMs;
    const outcome = this.deps.scheduler.submit(submission);
    if (!outcome.accepted) {
      const status = outcome.reasons.some((reason) => /capacit/i.test(reason)) ? 503 : 409;
      return {
        status,
        body: { ...errorBody(outcome.status, outcome.reasons), error: outcome.status },
      };
    }
    this.taskIndex.set(parsed.value.taskId, { fingerprint, acceptedAt: Date.now() });
    this.knownTasks.add(parsed.value.taskId);
    return {
      status: 202,
      body: {
        schemaVersion: SCHEMA_VERSION,
        taskId: parsed.value.taskId,
        enforced: { priority: PRIORITY.Plan, origin: 'plan' },
      },
    };
  }

  private handleTaskGet(taskId: string): Reply {
    const lookup = this.taskLookup(taskId);
    if (lookup.state === 'known') {
      if (lookup.result) return { status: 200, body: lookup.result };
      return {
        status: 202,
        body: { state: 'in_flight', taskId, hint: 'no terminal result yet' },
      };
    }
    if (lookup.state === 'expired') {
      return {
        status: 410,
        body: {
          error: 'result expired',
          taskId,
          hint: 'terminal result body expired; the identity is still known',
        },
      };
    }
    return { status: 404, body: { error: 'unknown task', taskId } };
  }

  private taskLookup(taskId: string): {
    state: 'known' | 'expired' | 'unknown';
    result?: TaskResult;
  } {
    if (this.deps.ledger) {
      try {
        const entry = this.deps.ledger.lookup(taskId);
        if (entry.state === 'known') {
          return entry.result ? { state: 'known', result: entry.result } : { state: 'known' };
        }
        if (entry.state === 'expired') return { state: 'expired' };
      } catch (error) {
        this.log('task ledger lookup failed', {
          taskId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    // No ledger (or the ledger has no history): use the scheduler result and the
    // bridge's own record of accepted task ids. This cannot distinguish
    // "expired" from "in flight" — the ledger dependency is required for that.
    const result = this.deps.scheduler.result(taskId);
    if (result) return { state: 'known', result };
    const current = this.deps.scheduler.state().current;
    if (current?.taskId === taskId) return { state: 'known' };
    if (this.knownTasks.has(taskId)) return { state: 'known' };
    return { state: 'unknown' };
  }

  // -- events -------------------------------------------------------------

  private handleEvents(url: URL): Reply {
    const afterRaw = url.searchParams.get('after');
    let after = 0;
    if (afterRaw != null) {
      const parsed = parseNonNegativeInt(afterRaw);
      if (parsed == null) {
        return {
          status: 400,
          body: errorBody('invalid', ['after must be a safe non-negative integer']),
        };
      }
      after = parsed;
    }
    let limit: number | undefined;
    const limitRaw = url.searchParams.get('limit');
    if (limitRaw != null) {
      const parsed = parseNonNegativeInt(limitRaw);
      if (parsed == null || parsed < 1 || parsed > 1000) {
        return {
          status: 400,
          body: errorBody('invalid', ['limit must be an integer 1..1000']),
        };
      }
      limit = parsed;
    }
    const page: EventPage =
      limit == null
        ? this.deps.scheduler.eventsAfter(after)
        : this.deps.scheduler.eventsAfter(after, limit);
    return ok(200, {
      events: page.events,
      nextCursor: page.nextCursor,
      gap: page.gap,
    });
  }

  // -- companion signals & proactive submission ---------------------------

  private handleSignals(url: URL): Reply {
    const afterRaw = url.searchParams.get('after');
    let after = 0;
    if (afterRaw != null) {
      const parsed = parseNonNegativeInt(afterRaw);
      if (parsed == null) {
        return {
          status: 400,
          body: errorBody('invalid', ['after must be a safe non-negative integer']),
        };
      }
      after = parsed;
    }
    let limit = 50;
    const limitRaw = url.searchParams.get('limit');
    if (limitRaw != null) {
      const parsed = parseNonNegativeInt(limitRaw);
      if (parsed == null || parsed < 1 || parsed > 200) {
        return {
          status: 400,
          body: errorBody('invalid', ['limit must be an integer 1..200']),
        };
      }
      limit = parsed;
    }
    const page = this.deps.signals
      ? this.deps.signals(after, limit)
      : { signals: [] as CompanionSignal[], nextCursor: after };
    return ok(200, {
      signals: page.signals,
      nextCursor: page.nextCursor,
      sessionId: this.liveSessionId(),
      intentRevision: this.deps.scheduler.intentRevision(),
    });
  }

  private async handleProactiveSubmit(req: IncomingMessage): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateTaskRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };

    const skill = this.deps.skills().find((entry) => entry.id === parsed.value.skillId);
    if (!skill) {
      return {
        status: 400,
        body: errorBody('unknown_skill', [`unknown skill: ${parsed.value.skillId}`]),
      };
    }
    const bound = compileParams(skill.paramsSchema ?? (SAFE_OBJECT as Record<string, unknown>))(
      parsed.value.params ?? {},
    );
    if (!bound.ok) return { status: 400, body: errorBody('invalid_params', bound.reasons) };

    const submission: TaskSubmission = {
      taskId: parsed.value.taskId,
      skillId: parsed.value.skillId,
      params: bound.value,
      priority: PRIORITY.Proactive,
      origin: 'proactive',
      sessionId: this.liveSessionId(),
      intentRevision: this.deps.scheduler.intentRevision(),
    };
    if (parsed.value.timeoutMs != null) submission.timeoutMs = parsed.value.timeoutMs;
    const outcome = this.deps.scheduler.submit(submission);
    if (!outcome.accepted) {
      return {
        status: 409,
        body: { ...errorBody(outcome.status, outcome.reasons), error: outcome.status },
      };
    }
    this.knownTasks.add(parsed.value.taskId);
    return {
      status: 202,
      body: {
        schemaVersion: SCHEMA_VERSION,
        taskId: parsed.value.taskId,
        enforced: { priority: PRIORITY.Proactive, origin: 'proactive' },
      },
    };
  }

  // -- cancel / fault / say ----------------------------------------------

  private async handleCancel(req: IncomingMessage): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateCancelRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };
    const request = parsed.value;
    const liveSession = this.liveSessionId();
    const liveIntent = this.deps.scheduler.intentRevision();
    if (request.sessionId != null && request.sessionId !== liveSession) {
      return {
        status: 409,
        body: {
          ...errorBody('stale', [`stale sessionId: ${request.sessionId}`]),
          error: 'stale',
        },
      };
    }
    if (request.intentRevision != null && request.intentRevision !== liveIntent) {
      return {
        status: 409,
        body: {
          ...errorBody('stale', [
            `stale intentRevision: ${request.intentRevision} (live ${liveIntent})`,
          ]),
          error: 'stale',
        },
      };
    }

    if (request.planId != null) {
      const plan = this.deps.plans.get(request.planId);
      if (plan == null) {
        return {
          status: 404,
          body: { error: 'unknown plan', planId: request.planId },
        };
      }
      const outcome = this.deps.plans.cancel(request.planId, request.reason);
      if (!outcome.ok) {
        return {
          status: 409,
          body: {
            ...errorBody('cancel_failed', outcome.reasons),
            error: 'cancel failed',
            planId: request.planId,
          },
        };
      }
      const updated = this.deps.plans.get(request.planId);
      return ok(200, {
        ok: true,
        target: 'plan',
        planId: request.planId,
        status: updated?.status ?? 'cancelled',
        reasons: outcome.reasons,
      });
    }

    const taskId = request.taskId as string;
    const known = this.taskLookup(taskId);
    if (known.state === 'unknown') {
      return { status: 404, body: { error: 'unknown task', taskId } };
    }
    const outcome: CancelOutcome = this.deps.scheduler.cancel({
      taskId,
      ...(request.reason != null ? { reason: request.reason } : {}),
      sessionId: liveSession,
      intentRevision: liveIntent,
    });
    if (outcome.stale) {
      return {
        status: 409,
        body: {
          ...errorBody('stale', outcome.reasons.length > 0 ? outcome.reasons : ['stale identity']),
          error: 'stale',
          taskId,
        },
      };
    }
    if (!outcome.ok) {
      return {
        status: 409,
        body: {
          ...errorBody('cancel_failed', outcome.reasons),
          error: 'cancel failed',
          taskId,
        },
      };
    }
    return ok(200, {
      ok: true,
      target: 'task',
      taskId,
      cancelled: outcome.cancelled,
      reasons: outcome.reasons,
    });
  }

  private async handleFaultClear(req: IncomingMessage): Promise<Reply> {
    const raw = await readJsonBody(req, MAX_BODY_BYTES, { allowEmpty: true });
    if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) {
      return { status: 400, body: errorBody('invalid', ['body must be a JSON object']) };
    }
    const record = raw as Record<string, unknown>;
    if (record.reason != null && typeof record.reason !== 'string') {
      return { status: 400, body: errorBody('invalid', ['reason must be a string']) };
    }
    const reason = typeof record.reason === 'string' ? record.reason : undefined;
    const outcome = this.deps.scheduler.clearFault(reason);
    if (!outcome.ok) {
      return {
        status: 409,
        body: {
          ...errorBody('fault_not_cleared', outcome.reasons),
          error: 'fault not cleared',
          faults: this.faults(),
        },
      };
    }
    return ok(200, { ok: true, cleared: true, faults: this.faults() });
  }

  private async handleSay(req: IncomingMessage): Promise<Reply> {
    const body = await readJsonBody(req, MAX_BODY_BYTES);
    const parsed = validateSayRequest(body);
    if (!parsed.ok) return { status: 400, body: errorBody('invalid', parsed.reasons) };
    const { text, messageId, sessionId, intentRevision } = parsed.value;

    if (messageId != null) {
      const previous = this.sayIndex.get(messageId);
      if (previous != null) {
        if (
          previous.text === text &&
          previous.sessionId === sessionId &&
          previous.intentRevision === intentRevision
        ) {
          return ok(200, { ok: true, duplicate: true, messageId });
        }
        return {
          status: 409,
          body: {
            ...errorBody('conflict', ['messageId was already used with different content']),
            error: 'conflict',
            messageId,
          },
        };
      }
      if (this.sayIndex.size >= MAX_IDEMPOTENCY_ENTRIES) {
        return {
          status: 503,
          body: errorBody('capacity', ['say messageId index is full']),
        };
      }
    }

    const outcome = await this.deps.say(text, messageId);
    if (!outcome.ok) {
      const status = outcome.code === 'conflict' ? 409 : 400;
      return {
        status,
        body: errorBody(outcome.code ?? 'say_failed', outcome.reasons ?? ['say failed']),
      };
    }
    if (messageId != null) this.sayIndex.set(messageId, { text, sessionId, intentRevision });
    return ok(200, {
      ok: true,
      duplicate: outcome.duplicate ?? false,
      ...(messageId != null ? { messageId } : {}),
    });
  }

  private async handleVoice(req: IncomingMessage): Promise<Reply> {
    if (!this.deps.voiceInput) {
      return {
        status: 503,
        body: errorBody('voice_unavailable', ['voice input handler is not configured']),
      };
    }
    const raw = await readJsonBody(req, MAX_BODY_BYTES);
    if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) {
      return { status: 400, body: errorBody('invalid', ['body must be a JSON object']) };
    }
    const record = raw as Record<string, unknown>;
    if (typeof record.text !== 'string' || record.text.trim().length === 0) {
      return { status: 400, body: errorBody('invalid', ['text must be a non-empty string']) };
    }
    const text = record.text.trim();
    if (text.length > 512) {
      return { status: 400, body: errorBody('invalid', ['text must be <= 512 characters']) };
    }
    if (record.sender != null && (typeof record.sender !== 'string' || record.sender.trim().length === 0)) {
      return { status: 400, body: errorBody('invalid', ['sender must be a non-empty string']) };
    }
    if (record.echoToChat != null && typeof record.echoToChat !== 'boolean') {
      return { status: 400, body: errorBody('invalid', ['echoToChat must be a boolean']) };
    }
    const outcome = await this.deps.voiceInput({
      text,
      sender: typeof record.sender === 'string' ? record.sender.trim() : undefined,
      echoToChat: typeof record.echoToChat === 'boolean' ? record.echoToChat : undefined,
    });
    if (!outcome.ok) {
      return {
        status: 400,
        body: errorBody(outcome.code ?? 'voice_rejected', outcome.reasons ?? ['voice input rejected']),
      };
    }
    return ok(200, {
      ok: true,
      accepted: true,
      sender: outcome.sender,
      text: outcome.text,
      ...(outcome.lang ? { lang: outcome.lang } : {}),
    });
  }

  private handleBotReplies(url: URL): Reply {
    const afterRaw = url.searchParams.get('after');
    let after = 0;
    if (afterRaw != null) {
      const parsed = parseNonNegativeInt(afterRaw);
      if (parsed == null) {
        return {
          status: 400,
          body: errorBody('invalid', ['after must be a safe non-negative integer']),
        };
      }
      after = parsed;
    }
    let limit = 20;
    const limitRaw = url.searchParams.get('limit');
    if (limitRaw != null) {
      const parsed = parseNonNegativeInt(limitRaw);
      if (parsed == null || parsed < 1 || parsed > 100) {
        return {
          status: 400,
          body: errorBody('invalid', ['limit must be an integer 1..100']),
        };
      }
      limit = parsed;
    }
    const page = this.deps.botReplies
      ? this.deps.botReplies(after, limit)
      : { replies: [] as BotReplyEntry[], nextCursor: after };
    return ok(200, {
      replies: page.replies,
      nextCursor: page.nextCursor,
    });
  }

  // -- shared helpers -----------------------------------------------------

  private liveSessionId(): string {
    if (this.deps.sessionId) return this.deps.sessionId();
    return this.deps.scheduler.sessionId();
  }

  private faults(): FaultInfo[] {
    if (this.deps.faults) return this.deps.faults();
    return this.deps.scheduler.state().faults;
  }

  private skillContext(): SkillContext {
    if (this.deps.skillContext) return this.deps.skillContext();
    return {
      bot: null as unknown as SkillContext['bot'],
      hostPlayer: this.deps.hostPlayer ?? '',
      shared: new Map<string, unknown>(),
      observation: () => this.deps.observation(),
      log: () => {},
    };
  }

  private send(res: ServerResponse, status: number, payload: unknown): void {
    if (res.writableEnded) return;
    let text: string;
    let finalStatus = status;
    try {
      text = JSON.stringify(payload);
      if (typeof text !== 'string') text = 'null';
    } catch (error) {
      this.log('bridge response serialization failed', {
        error: error instanceof Error ? error.message : String(error),
      });
      finalStatus = 500;
      text = JSON.stringify(errorBody('internal', ['response serialization failed']));
    }
    const buffer = Buffer.from(text, 'utf8');
    try {
      res.writeHead(finalStatus, {
        'content-type': 'application/json; charset=utf-8',
        'content-length': String(buffer.length),
        'cache-control': 'no-store',
      });
      res.end(buffer);
    } catch (error) {
      this.log('bridge response write failed', {
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  private log(message: string, extra?: Record<string, unknown>): void {
    if (this.deps.log) this.deps.log(message, extra);
  }
}

/** Builds the bridge; nothing binds until {@link PlannerBridge.listen}. */
export function createPlannerBridge(deps: BridgeDeps): PlannerBridge {
  return new HttpPlannerBridge(deps);
}
