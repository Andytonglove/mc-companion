/**
 * Bridge transport tests: health, body limits, routing, catalogue/candidates,
 * command claim/ack, fault clear, cancel precedence, `/task` compatibility,
 * `/events` and `/say` de-dupe.
 *
 * `CommandLog` and `TaskLedger` are the real core classes; the scheduler and
 * `PlanExecutor` are focused fakes because this file exercises transport and
 * mapping, not the state machine (that is `plans.test.ts` over the real core).
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type {
  ActiveTaskView,
  CancelOutcome,
  CancelRequest,
  CommandPage,
  FaultInfo,
  Observation,
  PlanAcceptOutcome,
  PlanRecord,
  SchedulerPort,
  SchedulerState,
  SkillContext,
  SkillDefinition,
  SubmitOutcome,
  TaskEvent,
  TaskResult,
  TaskSubmission,
} from '../../src/core/types.js';
import { PRIORITY } from '../../src/core/types.js';
import { CommandLog } from '../../src/core/commands.js';
import { TaskLedger } from '../../src/core/ledger.js';
import { canonicalStringify, type PlanRequest } from '../../src/bridge/protocol.js';
import {
  createPlannerBridge,
  type BridgeDeps,
  type PlanExecutorPort,
  type PlannerBridge,
} from '../../src/bridge/plannerBridge.js';

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

class FakeScheduler implements SchedulerPort {
  session = 's-test';
  intent = 3;
  stateName: SchedulerState['state'] = 'idle';
  faultList: FaultInfo[] = [];
  current: ActiveTaskView | null = null;
  queueDepth = 0;
  bodyOperations = 0;
  metrics: Record<string, number> = { tasks: 1 };
  submitted: TaskSubmission[] = [];
  results = new Map<string, TaskResult>();
  cancelCalls: CancelRequest[] = [];
  cancelResult: CancelOutcome = { ok: true, cancelled: [], reasons: [], stale: false };
  submitResult: SubmitOutcome = { accepted: true };
  faultClear: { ok: boolean; reasons: string[] } = { ok: true, reasons: [] };
  eventList: TaskEvent[] = [];
  eventNextCursor = 0;
  eventGap = false;
  beginSessionCount = 0;
  beginIntentCount = 0;

  submit(submission: TaskSubmission): SubmitOutcome {
    this.submitted.push(submission);
    return this.submitResult;
  }

  cancel(request: CancelRequest): CancelOutcome {
    this.cancelCalls.push(request);
    return this.cancelResult;
  }

  result(taskId: string): TaskResult | null {
    return this.results.get(taskId) ?? null;
  }

  state(): SchedulerState {
    return {
      sessionId: this.session,
      intentRevision: this.intent,
      state: this.stateName,
      faults: this.faultList,
      current: this.current,
      queueDepth: this.queueDepth,
      bodyOperations: this.bodyOperations,
      metrics: this.metrics,
    };
  }

  sessionId(): string {
    return this.session;
  }

  intentRevision(): number {
    return this.intent;
  }

  beginSession(reason: string): string {
    void reason;
    this.beginSessionCount += 1;
    this.session = `s-${this.beginSessionCount}`;
    return this.session;
  }

  beginIntent(reason: string, kind: 'command' | 'stop'): number {
    void reason;
    void kind;
    this.beginIntentCount += 1;
    this.intent += 1;
    return this.intent;
  }

  clearFault(reason?: string): { ok: boolean; reasons: string[] } {
    void reason;
    return this.faultClear;
  }

  eventsAfter(cursor: number, limit?: number): { events: TaskEvent[]; nextCursor: number; gap: boolean } {
    const events = this.eventList.filter((event) => event.cursor > cursor);
    return {
      events: limit == null ? events : events.slice(0, limit),
      nextCursor: this.eventNextCursor,
      gap: this.eventGap,
    };
  }

  onTaskEnd(): () => void {
    return () => {};
  }

  onPlanEnd(): () => void {
    return () => {};
  }
}

class FakePlans implements PlanExecutorPort {
  records = new Map<string, PlanRecord>();
  fingerprints = new Map<string, string>();
  acceptCalls: unknown[] = [];
  forcedOutcome: PlanAcceptOutcome | null = null;
  capacity = false;
  now = 1_700_000_000_000;
  cancelCalls: { planId: string; reason?: string }[] = [];
  cancelOutcome: { ok: boolean; reasons: string[] } = { ok: true, reasons: [] };

  accept(body: unknown): PlanAcceptOutcome {
    this.acceptCalls.push(body);
    if (this.forcedOutcome) return this.forcedOutcome;
    const request = body as PlanRequest;
    const fingerprint = canonicalStringify(body);
    const existing = this.records.get(request.planId);
    if (existing) {
      if (this.fingerprints.get(request.planId) === fingerprint) {
        return { ok: true, plan: existing, duplicate: true };
      }
      return { ok: false, code: 'conflict', reasons: ['planId already used with different content'] };
    }
    if (request.expiresAt != null && request.expiresAt < this.now) {
      return { ok: false, code: 'stale', reasons: ['plan expired before acceptance'] };
    }
    if (this.capacity) {
      return { ok: false, code: 'capacity', reasons: ['plan ledger is full'] };
    }
    const record: PlanRecord = {
      schemaVersion: '1',
      sessionId: request.sessionId,
      intentRevision: request.intentRevision,
      requestId: request.requestId,
      planId: request.planId,
      priority: request.commandId != null ? PRIORITY.Player : PRIORITY.Plan,
      acceptedAt: this.now,
      updatedAt: this.now,
      revision: 1,
      status: 'accepted',
      steps: request.steps.map((step) => ({
        taskId: step.taskId,
        skillId: step.skillId,
        params: step.params,
        status: 'pending',
      })),
    };
    if (request.commandId != null) record.commandId = request.commandId;
    if (request.expiresAt != null) record.expiresAt = request.expiresAt;
    this.records.set(record.planId, record);
    this.fingerprints.set(record.planId, fingerprint);
    return { ok: true, plan: record, duplicate: false };
  }

  get(planId: string): PlanRecord | null {
    return this.records.get(planId) ?? null;
  }

  cancel(planId: string, reason?: string): { ok: boolean; reasons: string[] } {
    const call: { planId: string; reason?: string } = { planId };
    if (reason != null) call.reason = reason;
    this.cancelCalls.push(call);
    if (!this.cancelOutcome.ok) return this.cancelOutcome;
    const record = this.records.get(planId);
    if (record) {
      record.status = 'cancelled';
      record.revision += 1;
    }
    return { ok: true, reasons: [] };
  }
}

// ---------------------------------------------------------------------------
// Local skill catalogue (two runnable, one precondition-blocked)
// ---------------------------------------------------------------------------

interface SkillsHarness {
  skills: SkillDefinition<any>[];
  runCalls: string[];
}

function localSkills(): SkillsHarness {
  const runCalls: string[] = [];
  const inventory: SkillDefinition<any> = {
    id: 'inventory',
    title: 'Inventory',
    description: 'Counts the real inventory stacks',
    paramsSchema: { type: 'object', additionalProperties: false, properties: {} },
    interruptible: true,
    maxRuntimeMs: 5000,
    estimatedMs: 5,
    preconditions: () => ({ ok: true, reasons: [] }),
    run: async () => {
      runCalls.push('inventory');
      return { ok: true, data: { kind: 'inventory' } };
    },
  };
  const collect: SkillDefinition<any> = {
    id: 'collect_blocks',
    title: 'Collect blocks',
    description: 'Digs a visible block and verifies the drop',
    interruptible: true,
    maxRuntimeMs: 120000,
    estimatedMs: 2000,
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['block'],
      properties: {
        block: { type: 'string' },
        count: { type: 'integer', minimum: 1, maximum: 256, default: 16 },
        radius: { type: 'integer', minimum: 1, maximum: 128, default: 48 },
      },
    },
    preconditions: (ctx, params) => {
      void ctx;
      const block = (params as { block?: unknown } | undefined)?.block;
      return block == null
        ? { ok: false, reasons: ['missing parameter: block'] }
        : { ok: false, reasons: [`missing material: ${String(block)}`] };
    },
    run: async () => {
      runCalls.push('collect_blocks');
      return { ok: true, metrics: { collected: 1 } };
    },
  };
  const follow: SkillDefinition<any> = {
    id: 'follow',
    title: 'Follow host',
    description: 'Keeps a distance from the host player',
    interruptible: true,
    maxRuntimeMs: 600000,
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        distance: { type: 'number', minimum: 1, maximum: 32, default: 3 },
        durationMs: { type: 'integer', minimum: 1000, maximum: 3600000, default: 600000 },
      },
    },
    preconditions: () => ({ ok: false, reasons: ['host not visible'] }),
    run: async () => {
      runCalls.push('follow');
      return { ok: true };
    },
  };
  return { skills: [inventory, collect, follow], runCalls };
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const OBSERVATION: Observation = {
  ts: 1,
  sessionId: 's-test',
  bot: {
    username: 'Companion',
    position: { x: 0, y: 64, z: 0 },
    health: 20,
    food: 20,
    oxygen: 20,
    inWater: false,
    onFire: false,
    dimension: 'minecraft:overworld',
  },
  inventory: [],
  equipment: {
    hand: null,
    'off-hand': null,
    head: null,
    torso: null,
    legs: null,
    feet: null,
  },
  entities: [],
  currentTask: null,
  chat: [],
  host: null,
};

interface Harness {
  bridge: PlannerBridge;
  base: string;
  scheduler: FakeScheduler;
  plans: FakePlans;
  commands: CommandLog;
  ledger: TaskLedger;
  skills: SkillDefinition<any>[];
  runCalls: string[];
  sayCalls: { text: string; messageId?: string }[];
  clock: { now: number };
}

async function startBridge(overrides: Partial<BridgeDeps> = {}): Promise<Harness> {
  const scheduler = new FakeScheduler();
  const plans = new FakePlans();
  const commands = new CommandLog({
    sessionId: () => scheduler.session,
    intentRevision: () => scheduler.intent,
  });
  const clock = { now: Date.now() };
  const ledger = new TaskLedger({ now: () => clock.now, resultTtlMs: 1000 });
  const { skills, runCalls } = localSkills();
  const sayCalls: { text: string; messageId?: string }[] = [];
  const context: SkillContext = {
    bot: {} as SkillContext['bot'],
    hostPlayer: 'Owner',
    shared: new Map(),
    observation: () => OBSERVATION,
    log: () => {},
  };
  const deps: BridgeDeps = {
    host: '127.0.0.1',
    port: 0,
    scheduler,
    plans,
    commands,
    observation: () => OBSERVATION,
    skills: () => skills,
    say: async (text, messageId) => {
      const call: { text: string; messageId?: string } = { text };
      if (messageId != null) call.messageId = messageId;
      sayCalls.push(call);
      return { ok: true };
    },
    ledger,
    skillContext: () => context,
    log: () => {},
    ...overrides,
  };
  const bridge = createPlannerBridge(deps);
  const { url } = await bridge.listen();
  return { bridge, base: url, scheduler, plans, commands, ledger, skills, runCalls, sayCalls, clock };
}

function client(base: string) {
  return {
    async get(path: string): Promise<{ status: number; body: any; res: Response }> {
      const res = await fetch(`${base}${path}`);
      const body = (await res.json()) as any;
      return { status: res.status, body, res };
    },
    async post(path: string, body: unknown): Promise<{ status: number; body: any; res: Response }> {
      const res = await fetch(`${base}${path}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: typeof body === 'string' ? body : JSON.stringify(body),
      });
      const parsed = (await res.json()) as any;
      return { status: res.status, body: parsed, res };
    },
  };
}

async function withBridge(
  run: (h: Harness, c: ReturnType<typeof client>) => Promise<void>,
  overrides: Partial<BridgeDeps> = {},
): Promise<void> {
  const harness = await startBridge(overrides);
  try {
    await run(harness, client(harness.base));
  } finally {
    await harness.bridge.close();
  }
}

const planStep = (taskId: string, skillId = 'inventory', params: Record<string, unknown> = {}) => ({
  taskId,
  skillId,
  params,
});

const planRequest = (overrides: Record<string, unknown> = {}) => ({
  schemaVersion: '1',
  sessionId: 's-test',
  intentRevision: 3,
  requestId: 'request-1',
  planId: 'plan-1',
  steps: [planStep('plan-1-s0')],
  ...overrides,
});

// ---------------------------------------------------------------------------
// Health / routing / body handling
// ---------------------------------------------------------------------------

test('health exposes capabilities, live session, state and faults', async () => {
  await withBridge(async (h, c) => {
    h.scheduler.stateName = 'fault';
    h.scheduler.faultList = [{ code: 'STOP_TIMEOUT', reason: 'dig did not stop', at: 42 }];
    const { status, body } = await c.get('/health');
    assert.equal(status, 200);
    assert.equal(body.ok, true);
    assert.equal(body.schemaVersion, '1');
    assert.deepEqual(body.capabilities, ['plans', 'command-claims']);
    assert.equal(body.sessionId, 's-test');
    assert.equal(body.intentRevision, 3);
    assert.equal(body.state, 'fault');
    assert.equal(body.faults.length, 1);
    assert.equal(body.faults[0].code, 'STOP_TIMEOUT');
  });
});

test('health uses the injected sessionId/faults deps when supplied', async () => {
  await withBridge(
    async (_h, c) => {
      const { body } = await c.get('/health');
      assert.equal(body.sessionId, 's-injected');
      assert.equal(body.faults.length, 1);
      assert.equal(body.faults[0].code, 'INJECTED');
    },
    {
      sessionId: () => 's-injected',
      faults: () => [{ code: 'INJECTED', reason: 'dep', at: 1 }],
    },
  );
});

test('state includes scheduler snapshot and merged bridge metrics', async () => {
  await withBridge(
    async (h, c) => {
      h.scheduler.queueDepth = 2;
      h.scheduler.bodyOperations = 1;
      const { status, body } = await c.get('/state');
      assert.equal(status, 200);
      assert.equal(body.schemaVersion, '1');
      assert.equal(body.sessionId, 's-test');
      assert.equal(body.state, 'idle');
      assert.equal(body.queueDepth, 2);
      assert.equal(body.bodyOperations, 1);
      assert.equal(body.metrics.tasks, 1);
      assert.equal(body.metrics.bridgeLatency, 5);
    },
    { metrics: { snapshot: () => ({ bridgeLatency: 5 }) } },
  );
});

test('observation is returned raw', async () => {
  await withBridge(async (_h, c) => {
    const { status, body } = await c.get('/observation');
    assert.equal(status, 200);
    assert.equal(body.sessionId, 's-test');
    assert.equal(body.bot.username, 'Companion');
    assert.equal(body.schemaVersion, undefined);
  });
});

test('unknown route is 404 JSON without a stack trace', async () => {
  await withBridge(async (_h, c) => {
    const { status, body, res } = await c.get('/no-such-route');
    assert.equal(status, 404);
    assert.equal(typeof body, 'object');
    assert.equal(body.ok, false);
    assert.equal(body.error, 'not found');
    assert.match(res.headers.get('content-type') ?? '', /^application\/json/);
    assert.equal(res.headers.get('access-control-allow-origin'), null);
  });
});

test('invalid JSON, arrays and scalars are 400 and never reach the plan layer', async () => {
  await withBridge(async (h, c) => {
    const broken = await c.post('/plans', '{oops');
    assert.equal(broken.status, 400);
    assert.equal(broken.body.ok, false);

    const array = await c.post('/plans', [planRequest()]);
    assert.equal(array.status, 400);

    const scalar = await c.post('/plans', 42);
    assert.equal(scalar.status, 400);

    assert.equal(h.plans.acceptCalls.length, 0);
  });
});

test('request bodies above 65536 bytes are 413', async () => {
  await withBridge(async (h, c) => {
    const huge = await c.post('/plans', JSON.stringify({ pad: 'x'.repeat(70000) }));
    assert.equal(huge.status, 413);
    assert.equal(huge.body.ok, false);
    assert.equal(h.plans.acceptCalls.length, 0);
  });
});

test('non-loopback hosts are refused and url() stays empty before listen', async () => {
  const scheduler = new FakeScheduler();
  const plans = new FakePlans();
  const commands = new CommandLog();
  const bridge = createPlannerBridge({
    host: '0.0.0.0',
    port: 0,
    scheduler,
    plans,
    commands,
    observation: () => OBSERVATION,
    skills: () => [],
    say: async () => ({ ok: true }),
  });
  assert.equal(bridge.url(), '');
  await assert.rejects(() => bridge.listen(), /loopback/);
  await bridge.close();
});

test('close() is graceful and idempotent', async () => {
  const h = await startBridge();
  const { url } = await h.bridge.listen();
  assert.equal(url, h.base);
  await h.bridge.close();
  assert.equal(h.bridge.url(), '');
  await h.bridge.close();
  await assert.rejects(() => fetch(`${h.base}/health`));
});

// ---------------------------------------------------------------------------
// Catalogue and candidates
// ---------------------------------------------------------------------------

test('skills without all=1 lists every summary and no diagnoses', async () => {
  await withBridge(async (h, c) => {
    const { status, body } = await c.get('/skills');
    assert.equal(status, 200);
    assert.equal(body.schemaVersion, '1');
    assert.equal(body.count, 3);
    assert.equal(body.skills.length, 3);
    assert.deepEqual(
      body.skills.map((skill: any) => skill.id),
      h.skills.map((skill) => skill.id),
    );
    assert.equal(body.diagnoses, undefined);
    // A skill whose preconditions fail right now is still catalogued.
    assert.ok(body.skills.some((skill: any) => skill.id === 'follow'));
  });
});

test('skills?all=1 adds diagnoses without hiding blocked skills', async () => {
  await withBridge(async (_h, c) => {
    const { status, body } = await c.get('/skills?all=1');
    assert.equal(status, 200);
    assert.equal(body.skills.length, 3);
    assert.equal(body.diagnoses.length, 3);
    const follow = body.diagnoses.find((entry: any) => entry.skillId === 'follow');
    assert.equal(follow.ok, false);
    assert.match(follow.reasons.join(' '), /host not visible/);
    const inventory = body.diagnoses.find((entry: any) => entry.skillId === 'inventory');
    assert.equal(inventory.ok, true);
  });
});

test('POST /candidates binds defaults, runs preconditions and executes nothing', async () => {
  await withBridge(async (h, c) => {
    const { status, body } = await c.post('/candidates', {
      bindings: { collect_blocks: { block: 'oak_log' } },
    });
    assert.equal(status, 200);
    assert.equal(body.schemaVersion, '1');
    assert.equal(body.candidates.length, 1);
    const candidate = body.candidates[0];
    assert.equal(candidate.skillId, 'collect_blocks');
    assert.equal(candidate.params.block, 'oak_log');
    assert.equal(candidate.params.count, 16);
    assert.equal(candidate.params.radius, 48);
    assert.equal(candidate.ok, false);
    assert.match(candidate.reasons.join(' '), /missing material/);
    assert.deepEqual(body.rejected, []);
    assert.deepEqual(h.runCalls, []);
    assert.equal(body.diagnoses.length, 3);
  });
});

test('POST /candidates rejects unknown skills and invalid params per binding', async () => {
  await withBridge(async (h, c) => {
    const unknown = await c.post('/candidates', { bindings: { teleport: {} } });
    assert.equal(unknown.status, 200);
    assert.equal(unknown.body.candidates.length, 0);
    assert.match(unknown.body.rejected[0].reasons.join(' '), /unknown skill: teleport/);

    const badParams = await c.post('/candidates', {
      bindings: { collect_blocks: { count: 'many' } },
    });
    assert.equal(badParams.status, 200);
    assert.equal(badParams.body.rejected.length, 1);
    assert.ok(badParams.body.rejected[0].reasons.length > 0);
    assert.deepEqual(h.runCalls, []);
  });
});

test('GET /candidates binds defaults and reports unbindable skills as rejected', async () => {
  await withBridge(async (_h, c) => {
    const { status, body } = await c.get('/candidates');
    assert.equal(status, 200);
    // inventory + follow bind with defaults; collect_blocks requires `block`.
    assert.equal(body.candidates.length, 2);
    assert.equal(body.rejected.length, 1);
    assert.equal(body.rejected[0].skillId, 'collect_blocks');
    assert.match(body.rejected[0].reasons.join(' '), /block/);
    // Rejected for binding is *not* hidden from the catalogue.
    assert.equal(body.diagnoses.length, 3);
  });
});

// ---------------------------------------------------------------------------
// Commands: page / claim / ack
// ---------------------------------------------------------------------------

test('commands page reports cursor, gap and the live session/intent', async () => {
  await withBridge(async (h, c) => {
    h.commands.append({
      kind: 'control',
      text: '收集两块橡木原木',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    h.commands.append({
      kind: 'chat',
      text: '你好',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    const { status, body } = await c.get('/commands?after=0');
    assert.equal(status, 200);
    assert.equal(body.schemaVersion, '1');
    assert.equal(body.commands.length, 2);
    assert.equal(body.nextCursor, 2);
    assert.equal(body.gap, false);
    assert.equal(body.sessionId, 's-test');
    assert.equal(body.intentRevision, 3);
    assert.equal(body.commands[0].kind, 'control');
  });
});

test('commands rejects a decimal after and an out-of-range waitMs', async () => {
  await withBridge(async (_h, c) => {
    const after = await c.get('/commands?after=1.5');
    assert.equal(after.status, 400);
    assert.match(after.body.reasons.join(' '), /after/);

    const wait = await c.get('/commands?after=0&waitMs=1001');
    assert.equal(wait.status, 400);

    const negativeAfter = await c.get('/commands?after=-1');
    assert.equal(negativeAfter.status, 400);
  });
});

test('commands long polls until a new command arrives', async () => {
  await withBridge(async (h, c) => {
    const started = Date.now();
    const pending = c.get('/commands?after=0&waitMs=500&pending=1');
    setTimeout(() => {
      h.commands.append({
        kind: 'control',
        text: '过来',
        from: 'Owner',
        sessionId: 's-test',
        intentRevision: 3,
      });
    }, 40);
    const { status, body } = await pending;
    const elapsed = Date.now() - started;
    assert.equal(status, 200);
    assert.equal(body.commands.length, 1);
    assert.ok(elapsed >= 20, `long poll resolved too early (${elapsed}ms)`);
    assert.ok(elapsed < 1000, `long poll did not wake up (${elapsed}ms)`);
  });
});

test('claim is unique, replays the same requestId and conflicts with another', async () => {
  await withBridge(async (h, c) => {
    h.commands.append({
      kind: 'control',
      text: '收集两块橡木原木',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    const claim = (requestId: string, sessionId = 's-test', intentRevision = 3) =>
      c.post('/commands/1/claim', { requestId, sessionId, intentRevision });

    const first = await claim('request-a');
    assert.equal(first.status, 200);
    assert.equal(first.body.duplicate, false);
    assert.equal(first.body.command.requestId, 'request-a');
    assert.equal(first.body.command.status, 'claimed');
    assert.equal(first.body.id, 1);

    const again = await claim('request-a');
    assert.equal(again.status, 200);
    assert.equal(again.body.duplicate, true);
    assert.equal(again.body.command.requestId, 'request-a');

    const other = await claim('request-b');
    assert.equal(other.status, 409);
    assert.equal(other.body.ok, false);
    assert.match(other.body.reasons.join(' '), /already claimed/);

    const stale = await claim('request-a', 's-old');
    assert.equal(stale.status, 409);

    const unknown = await c.post('/commands/999/claim', {
      requestId: 'request-a',
      sessionId: 's-test',
      intentRevision: 3,
    });
    assert.equal(unknown.status, 404);

    const malformed = await c.post('/commands/1/claim', { requestId: '', sessionId: 's-test', intentRevision: 3 });
    assert.equal(malformed.status, 400);
  });
});

test('chat commands can be claimed but stay read-only for plans', async () => {
  await withBridge(async (h, c) => {
    const record = h.commands.append({
      kind: 'chat',
      text: '你好',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    const { status, body } = await c.post(`/commands/${record.id}/claim`, {
      requestId: 'request-chat',
      sessionId: 's-test',
      intentRevision: 3,
    });
    assert.equal(status, 200);
    assert.equal(body.command.kind, 'chat');
  });
});

test('ack is idempotent for identical content and conflicts on change', async () => {
  await withBridge(async (h, c) => {
    h.commands.append({
      kind: 'control',
      text: '收集两块橡木原木',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    await c.post('/commands/1/claim', {
      requestId: 'request-a',
      sessionId: 's-test',
      intentRevision: 3,
    });
    const ack = (status: string, detail?: string) =>
      c.post('/commands/1/ack', {
        sessionId: 's-test',
        intentRevision: 3,
        requestId: 'request-a',
        status,
        ...(detail != null ? { detail } : {}),
      });

    const first = await ack('no_plan', '目标当前不受支持');
    assert.equal(first.status, 200);
    assert.equal(first.body.command.status, 'done');
    assert.equal(first.body.command.detail, '目标当前不受支持');

    const repeat = await ack('no_plan', '目标当前不受支持');
    assert.equal(repeat.status, 200);
    assert.equal(repeat.body.duplicate, true);

    const conflict = await ack('failed');
    assert.equal(conflict.status, 409);
  });
});

test('ack on an unclaimed or unknown command is rejected', async () => {
  await withBridge(async (h, c) => {
    h.commands.append({
      kind: 'control',
      text: '收集',
      from: 'Owner',
      sessionId: 's-test',
      intentRevision: 3,
    });
    const unclaimed = await c.post('/commands/1/ack', {
      sessionId: 's-test',
      intentRevision: 3,
      requestId: 'request-a',
      status: 'done',
    });
    assert.equal(unclaimed.status, 409);

    const unknown = await c.post('/commands/42/ack', {
      sessionId: 's-test',
      intentRevision: 3,
      requestId: 'request-a',
      status: 'done',
    });
    assert.equal(unknown.status, 404);
  });
});

// ---------------------------------------------------------------------------
// Plans (fake executor: transport/envelope only)
// ---------------------------------------------------------------------------

test('POST /plans maps a new plan to 202 with the authoritative record and enforced priority', async () => {
  await withBridge(async (h, c) => {
    const { status, body } = await c.post('/plans', planRequest());
    assert.equal(status, 202);
    assert.equal(body.planId, 'plan-1');
    assert.equal(body.status, 'accepted');
    assert.equal(body.duplicate, false);
    assert.deepEqual(body.enforced, { priority: 3, origin: 'plan' });
    assert.equal(body.steps[0].taskId, 'plan-1-s0');
    assert.equal(h.plans.acceptCalls.length, 1);
  });
});

test('POST /plans replays the same content as 200 duplicate and conflicts on change', async () => {
  await withBridge(async (h, c) => {
    const request = planRequest();
    const first = await c.post('/plans', request);
    assert.equal(first.status, 202);
    const replay = await c.post('/plans', request);
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);

    const changed = await c.post('/plans', {
      ...request,
      steps: [planStep('plan-1-s0', 'follow', { durationMs: 5000 })],
    });
    assert.equal(changed.status, 409);
    assert.equal(h.plans.acceptCalls.length, 3);
  });
});

test('command-bound plans report the enforced Player priority', async () => {
  await withBridge(async (_h, c) => {
    const { status, body } = await c.post('/plans', planRequest({ commandId: 7 }));
    assert.equal(status, 202);
    assert.deepEqual(body.enforced, { priority: 1, origin: 'plan' });
    assert.equal(body.priority, 1);
  });
});

test('POST /plans rejects five steps and non-last follow without duration atomically', async () => {
  await withBridge(async (h, c) => {
    const five = planRequest({
      planId: 'plan-five',
      requestId: 'request-five',
      steps: Array.from({ length: 5 }, (_, index) => planStep(`plan-five-s${index}`)),
    });
    const fiveResult = await c.post('/plans', five);
    assert.equal(fiveResult.status, 400);

    const followTail = planRequest({
      planId: 'plan-follow',
      requestId: 'request-follow',
      steps: [
        planStep('plan-follow-s0', 'follow', { distance: 3 }),
        planStep('plan-follow-s1'),
      ],
    });
    const followResult = await c.post('/plans', followTail);
    assert.equal(followResult.status, 400);
    assert.match(followResult.body.reasons.join(' '), /durationMs/);

    assert.equal(h.plans.acceptCalls.length, 0);
  });
});

test('POST /plans rejects an unknown skill and a params-schema violation before accept', async () => {
  await withBridge(async (h, c) => {
    const unknown = await c.post(
      '/plans',
      planRequest({
        planId: 'plan-unknown',
        requestId: 'request-unknown',
        steps: [planStep('plan-unknown-s0', 'teleport', {})],
      }),
    );
    assert.equal(unknown.status, 400);
    assert.match(unknown.body.reasons.join(' '), /not in the skill catalogue/);

    const badParams = await c.post(
      '/plans',
      planRequest({
        planId: 'plan-bad-params',
        requestId: 'request-bad-params',
        steps: [planStep('plan-bad-params-s0', 'collect_blocks', { block: 'oak_log', count: 'many' })],
      }),
    );
    assert.equal(badParams.status, 400);
    assert.match(badParams.body.reasons.join(' '), /count/);
    assert.equal(h.plans.acceptCalls.length, 0);
  });
});

test('POST /plans maps stale and capacity outcomes to 409 and 503', async () => {
  await withBridge(async (h, c) => {
    const expired = await c.post('/plans', planRequest({ expiresAt: 1000 }));
    assert.equal(expired.status, 409);

    h.plans.capacity = true;
    const full = await c.post(
      '/plans',
      planRequest({ planId: 'plan-full', requestId: 'request-full' }),
    );
    assert.equal(full.status, 503);
  });
});

test('GET /plans/:id returns the record or the unknown-history envelope', async () => {
  await withBridge(async (h, c) => {
    await c.post('/plans', planRequest());
    const known = await c.get('/plans/plan-1');
    assert.equal(known.status, 200);
    assert.equal(known.body.planId, 'plan-1');
    assert.equal(known.body.status, 'accepted');

    const unknown = await c.get('/plans/plan-never-seen');
    assert.equal(unknown.status, 200);
    assert.deepEqual(unknown.body, {
      schemaVersion: '1',
      planId: 'plan-never-seen',
      status: 'unknown',
      steps: [],
      revision: 0,
    });
    void h;
  });
});

// ---------------------------------------------------------------------------
// `/task` compatibility endpoint
// ---------------------------------------------------------------------------

const taskRequest = (overrides: Record<string, unknown> = {}) => ({
  schemaVersion: '1',
  taskId: 'task-compat-1',
  skillId: 'inventory',
  params: {},
  ...overrides,
});

test('POST /task forces Plan priority and origin and returns 202', async () => {
  await withBridge(async (h, c) => {
    const { status, body } = await c.post('/task', taskRequest());
    assert.equal(status, 202);
    assert.deepEqual(body, {
      schemaVersion: '1',
      taskId: 'task-compat-1',
      enforced: { priority: 3, origin: 'plan' },
    });
    assert.equal(h.scheduler.submitted.length, 1);
    assert.equal(h.scheduler.submitted[0]?.priority, PRIORITY.Plan);
    assert.equal(h.scheduler.submitted[0]?.origin, 'plan');
    assert.equal(h.scheduler.submitted[0]?.skillId, 'inventory');
  });
});

test('POST /task replays the same id+content as duplicate without re-submitting', async () => {
  await withBridge(async (h, c) => {
    await c.post('/task', taskRequest());
    const replay = await c.post('/task', taskRequest());
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(replay.body.state, 'in_flight');
    assert.equal(h.scheduler.submitted.length, 1);

    // The fingerprint is skillId + bound params only; timeoutMs is not identity.
    const timeoutOnly = await c.post('/task', taskRequest({ timeoutMs: 5000 }));
    assert.equal(timeoutOnly.status, 200);
    assert.equal(timeoutOnly.body.duplicate, true);
    assert.equal(h.scheduler.submitted.length, 1);

    const conflict = await c.post(
      '/task',
      taskRequest({ skillId: 'collect_blocks', params: { block: 'oak_log' } }),
    );
    assert.equal(conflict.status, 409);
    assert.match(conflict.body.reasons.join(' '), /different content/);
    assert.equal(h.scheduler.submitted.length, 1);
  });
});

test('POST /task returns the stored result for a finished duplicate', async () => {
  await withBridge(async (h, c) => {
    h.ledger.put({ taskId: 'task-done', skillId: 'inventory', status: 'success', durationMs: 7 });
    await c.post('/task', taskRequest({ taskId: 'task-done' }));
    const replay = await c.post('/task', taskRequest({ taskId: 'task-done' }));
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(replay.body.result.status, 'success');
    assert.equal(replay.body.result.durationMs, 7);
  });
});

test('POST /task rejects invalid bodies and unknown skills with 400', async () => {
  await withBridge(async (h, c) => {
    const invalid = await c.post('/task', { ...taskRequest(), priority: 1 });
    assert.equal(invalid.status, 400);

    const unknown = await c.post('/task', taskRequest({ skillId: 'teleport' }));
    assert.equal(unknown.status, 400);

    const rejected = await c.post('/task', taskRequest());
    assert.equal(rejected.status, 202);
    h.scheduler.submitResult = {
      accepted: false,
      status: 'unavailable',
      reasons: ['scheduler is faulted'],
    };
    const faulty = await c.post('/task', taskRequest({ taskId: 'task-faulted' }));
    assert.equal(faulty.status, 409);
  });
});

test('GET /tasks/:id serves terminal, in-flight, expired and unknown states', async () => {
  await withBridge(async (h, c) => {
    h.ledger.put({ taskId: 'task-terminal', skillId: 'inventory', status: 'success', durationMs: 3 });
    const terminal = await c.get('/tasks/task-terminal');
    assert.equal(terminal.status, 200);
    assert.equal(terminal.body.taskId, 'task-terminal');
    assert.equal(terminal.body.result, undefined);
    assert.equal(terminal.body.status, 'success');

    await c.post('/task', taskRequest({ taskId: 'task-running' }));
    const running = await c.get('/tasks/task-running');
    assert.equal(running.status, 202);
    assert.deepEqual(running.body, {
      state: 'in_flight',
      taskId: 'task-running',
      hint: 'no terminal result yet',
    });

    h.ledger.put({ taskId: 'task-expired', skillId: 'inventory', status: 'failed', durationMs: 1 });
    h.clock.now += 5000;
    const expired = await c.get('/tasks/task-expired');
    assert.equal(expired.status, 410);
    assert.equal(expired.body.error, 'result expired');
    assert.equal(expired.body.taskId, 'task-expired');

    const unknown = await c.get('/tasks/task-never');
    assert.equal(unknown.status, 404);
    assert.deepEqual(unknown.body, { error: 'unknown task', taskId: 'task-never' });
  });
});

test('GET /events reports cursor, gap and task_end/plan_end entries', async () => {
  await withBridge(async (h, c) => {
    h.scheduler.eventList = [
      {
        cursor: 1,
        ts: 10,
        kind: 'task_end',
        taskId: 't1',
        result: { taskId: 't1', skillId: 'inventory', status: 'success', durationMs: 2 },
      },
      { cursor: 2, ts: 11, kind: 'plan_end', planId: 'p1', planStatus: 'done' },
    ];
    h.scheduler.eventNextCursor = 2;
    const page = await c.get('/events?after=0');
    assert.equal(page.status, 200);
    assert.equal(page.body.events.length, 2);
    assert.deepEqual(
      page.body.events.map((event: any) => event.kind),
      ['task_end', 'plan_end'],
    );
    assert.equal(page.body.nextCursor, 2);
    assert.equal(page.body.gap, false);

    h.scheduler.eventGap = true;
    const gap = await c.get('/events?after=1');
    assert.equal(gap.status, 200);
    assert.equal(gap.body.events.length, 1);
    assert.equal(gap.body.gap, true);

    const bad = await c.get('/events?after=2.5');
    assert.equal(bad.status, 400);
  });
});

// ---------------------------------------------------------------------------
// Cancel / fault clear / say
// ---------------------------------------------------------------------------

test('cancel prefers planId over taskId and validates identity first', async () => {
  await withBridge(async (h, c) => {
    await c.post('/plans', planRequest());
    await c.post('/task', taskRequest({ taskId: 'task-1' }));

    const stale = await c.post('/cancel', { planId: 'plan-1', sessionId: 's-old' });
    assert.equal(stale.status, 409);
    assert.match(stale.body.reasons.join(' '), /stale sessionId/);

    const staleIntent = await c.post('/cancel', { planId: 'plan-1', intentRevision: 0 });
    assert.equal(staleIntent.status, 409);

    const planCancel = await c.post('/cancel', {
      planId: 'plan-1',
      taskId: 'task-1',
      reason: 'host said stop',
      sessionId: 's-test',
      intentRevision: 3,
    });
    assert.equal(planCancel.status, 200);
    assert.equal(planCancel.body.target, 'plan');
    assert.equal(planCancel.body.planId, 'plan-1');
    assert.equal(planCancel.body.status, 'cancelled');
    assert.equal(h.plans.cancelCalls.length, 1);
    assert.equal(h.scheduler.cancelCalls.length, 0);

    const unknownPlan = await c.post('/cancel', { planId: 'plan-never' });
    assert.equal(unknownPlan.status, 404);

    const taskCancel = await c.post('/cancel', { taskId: 'task-1', reason: 'stop' });
    assert.equal(taskCancel.status, 200);
    assert.equal(taskCancel.body.target, 'task');
    assert.equal(h.scheduler.cancelCalls.length, 1);
    assert.equal(h.scheduler.cancelCalls[0]?.taskId, 'task-1');
    assert.equal(h.scheduler.cancelCalls[0]?.sessionId, 's-test');

    const unknownTask = await c.post('/cancel', { taskId: 'task-never' });
    assert.equal(unknownTask.status, 404);

    const noTarget = await c.post('/cancel', { reason: 'stop' });
    assert.equal(noTarget.status, 400);
  });
});

test('fault/clear is 409 until the scheduler confirms stabilisation', async () => {
  await withBridge(async (h, c) => {
    h.scheduler.faultClear = { ok: false, reasons: ['handover still stopping raw dig'] };
    const refused = await c.post('/fault/clear', { reason: 'operator' });
    assert.equal(refused.status, 409);
    assert.equal(refused.body.ok, false);
    assert.match(refused.body.reasons.join(' '), /still stopping/);
    assert.equal(refused.body.faults.length, 0);

    h.scheduler.faultClear = { ok: true, reasons: [] };
    const cleared = await c.post('/fault/clear', {});
    assert.equal(cleared.status, 200);
    assert.equal(cleared.body.ok, true);
    assert.equal(cleared.body.cleared, true);

    // Empty body is accepted for this route only.
    const empty = await fetch(`${h.base}/fault/clear`, { method: 'POST' });
    assert.equal(empty.status, 200);
  });
});

test('say trims text, validates it and passes it to the injected sender', async () => {
  await withBridge(async (h, c) => {
    const ok = await c.post('/say', { text: '  收到，正在收集  ' });
    assert.equal(ok.status, 200);
    assert.equal(ok.body.ok, true);
    assert.deepEqual(h.sayCalls, [{ text: '收到，正在收集' }]);
  });
});

test('say rejects slash commands, control characters and oversize text', async () => {
  await withBridge(async (h, c) => {
    for (const text of ['/op Companion', 'a\u0007b', 'x'.repeat(201), '   ']) {
      const result = await c.post('/say', { text });
      assert.equal(result.status, 400, `should reject ${JSON.stringify(text)}`);
    }
    assert.deepEqual(h.sayCalls, []);
  });
});

test('say messageId replays the same message and conflicts on changed content', async () => {
  await withBridge(async (h, c) => {
    const payload = { text: '完成', messageId: 'msg-1', sessionId: 's-test', intentRevision: 3 };
    const first = await c.post('/say', payload);
    assert.equal(first.status, 200);
    assert.equal(first.body.duplicate, false);

    const replay = await c.post('/say', payload);
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(h.sayCalls.length, 1);

    const changed = await c.post('/say', { ...payload, text: '失败了' });
    assert.equal(changed.status, 409);
    assert.equal(h.sayCalls.length, 1);
  });
});

test('say maps a sender conflict to 409 and other failures to 400', async () => {
  let mode: 'conflict' | 'bad' = 'conflict';
  await withBridge(
    async (_h, c) => {
      const conflict = await c.post('/say', { text: '完成' });
      assert.equal(conflict.status, 409);
      mode = 'bad';
      const bad = await c.post('/say', { text: '完成' });
      assert.equal(bad.status, 400);
    },
    {
      say: async () =>
        mode === 'conflict'
          ? { ok: false, code: 'conflict', reasons: ['already queued'] }
          : { ok: false, code: 'nope', reasons: ['chat disabled'] },
    },
  );
});

test('GET /craft-check reports missing ingredients and recipes against live stock', async () => {
  const { createFakeBot } = await import('../helpers/fakeBot.js');
  const fake = createFakeBot({ inventory: [] });
  await withBridge(
    async (_h, c) => {
      const bad = await c.get('/craft-check');
      assert.equal(bad.status, 400);

      const missing = await c.get('/craft-check?item=stone_sword&count=1');
      assert.equal(missing.status, 200);
      assert.equal(missing.body.item, 'stone_sword');
      assert.equal(missing.body.craftable, true);
      assert.equal(missing.body.canCraftNow, false);
      assert.ok(Array.isArray(missing.body.shortages) && missing.body.shortages.length > 0);
    },
    {
      skillContext: () => ({
        bot: fake.bot,
        hostPlayer: 'Owner',
        shared: new Map(),
        observation: () => OBSERVATION,
        ownership: { current: () => 0, holds: () => true },
        log: () => {},
        track: <T>(p: Promise<T>) => p,
      }),
    },
  );
});

test('POST /voice validates payload and forwards to voiceInput handler', async () => {
  await withBridge(async (_h, c) => {
    const unconfigured = await c.post('/voice', { text: '过来' });
    assert.equal(unconfigured.status, 503);
  });

  const received: Array<{ text: string; sender?: string; echoToChat?: boolean }> = [];
  await withBridge(
    async (_h, c) => {
      const empty = await c.post('/voice', { text: '   ' });
      assert.equal(empty.status, 400);

      const okRes = await c.post('/voice', { text: '帮我挖点铁矿', echoToChat: true });
      assert.equal(okRes.status, 200);
      assert.equal(okRes.body.ok, true);
      assert.equal(okRes.body.accepted, true);
      assert.equal(okRes.body.sender, 'Owner');
      assert.equal(okRes.body.text, '帮我挖点铁矿');
      assert.deepEqual(received, [{ text: '帮我挖点铁矿', sender: undefined, echoToChat: true }]);
    },
    {
      voiceInput: (req) => {
        received.push(req);
        return { ok: true, sender: req.sender ?? 'Owner', text: req.text, lang: 'zh' };
      },
    },
  );
});

test('GET /bot-replies streams outgoing bot replies by cursor', async () => {
  const ring = [
    { seq: 1, ts: 1000, text: '收到', lang: 'zh' },
    { seq: 2, ts: 2000, text: '挖好铁矿了', lang: 'zh' },
  ];
  await withBridge(
    async (_h, c) => {
      const bad = await c.get('/bot-replies?after=-1');
      assert.equal(bad.status, 400);

      const first = await c.get('/bot-replies?after=0&limit=1');
      assert.equal(first.status, 200);
      assert.equal(first.body.replies.length, 1);
      assert.equal(first.body.replies[0].text, '收到');
      assert.equal(first.body.nextCursor, 1);

      const second = await c.get('/bot-replies?after=1&limit=10');
      assert.equal(second.status, 200);
      assert.equal(second.body.replies.length, 1);
      assert.equal(second.body.replies[0].text, '挖好铁矿了');
      assert.equal(second.body.nextCursor, 2);
    },
    {
      botReplies: (after, limit = 20) => {
        const replies = ring.filter((r) => r.seq > after).slice(0, limit);
        const nextCursor = replies.length > 0 ? replies[replies.length - 1]!.seq : Math.max(after, 2);
        return { replies, nextCursor };
      },
    },
  );
});
