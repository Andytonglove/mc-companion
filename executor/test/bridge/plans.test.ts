/**
 * Bridge integration tests over the real `TaskScheduler` + `CommandLog` +
 * `PlanLedger`/`PlanExecutor` and the fake bot, via the coordinator fixture.
 *
 * These cover what the transport tests fake: atomic acceptance/execution,
 * duplicate fingerprints, command-bound priority, plan cancellation precedence,
 * task compatibility end-to-end and the event stream (task_end + plan_end).
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  startCoordinatorFixture,
  type CoordinatorFixture,
  type CoordinatorFixtureOptions,
} from '../fixtures/coordinatorServer.js';

interface LiveIdentity {
  sessionId: string;
  intentRevision: number;
}

function client(baseUrl: string) {
  return {
    async get(path: string): Promise<{ status: number; body: any }> {
      const res = await fetch(`${baseUrl}${path}`);
      const body = (await res.json()) as any;
      return { status: res.status, body };
    },
    async post(path: string, body: unknown): Promise<{ status: number; body: any }> {
      const res = await fetch(`${baseUrl}${path}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      });
      const parsed = (await res.json()) as any;
      return { status: res.status, body: parsed };
    },
  };
}

type FixtureWithUrl = CoordinatorFixture & { baseUrl: string };
type Client = ReturnType<typeof client>;

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

async function poll<T>(
  probe: () => Promise<T | null>,
  label: string,
  timeoutMs = 5000,
): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = await probe();
    if (value != null) return value;
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${label}`);
    await sleep(20);
  }
}

async function withCoordinator(
  run: (fixture: FixtureWithUrl, c: Client) => Promise<void>,
  options: CoordinatorFixtureOptions = {},
): Promise<void> {
  const fixture = await startCoordinatorFixture(options);
  try {
    await run(fixture, client(fixture.baseUrl));
  } finally {
    await fixture.stop();
  }
}

async function liveIdentity(c: Client): Promise<LiveIdentity> {
  const health = await c.get('/health');
  assert.equal(health.status, 200);
  return { sessionId: health.body.sessionId, intentRevision: health.body.intentRevision };
}

let planSequence = 0;

function nextIds(): { planId: string; requestId: string } {
  planSequence += 1;
  return { planId: `plan-it-${planSequence}`, requestId: `request-it-${planSequence}` };
}

function planBody(
  live: LiveIdentity,
  ids: { planId: string; requestId: string },
  steps: Record<string, unknown>[],
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    schemaVersion: '1',
    sessionId: live.sessionId,
    intentRevision: live.intentRevision,
    requestId: ids.requestId,
    planId: ids.planId,
    steps,
    ...extra,
  };
}

function step(taskId: string, skillId = 'inventory', params: Record<string, unknown> = {}) {
  return { taskId, skillId, params };
}

const TERMINAL_PLAN_STATUSES = new Set(['done', 'failed', 'cancelled', 'unknown']);

async function waitPlanTerminal(c: Client, planId: string, timeoutMs = 5000): Promise<any> {
  return poll(
    async () => {
      const { status, body } = await c.get(`/plans/${planId}`);
      if (status !== 200) throw new Error(`GET /plans/${planId} -> ${status}`);
      return TERMINAL_PLAN_STATUSES.has(body.status) ? body : null;
    },
    `plan ${planId} terminal`,
    timeoutMs,
  );
}

async function waitTaskTerminal(c: Client, taskId: string, timeoutMs = 5000): Promise<any> {
  return poll(
    async () => {
      const { status, body } = await c.get(`/tasks/${taskId}`);
      return status === 200 ? body : null;
    },
    `task ${taskId} terminal`,
    timeoutMs,
  );
}

async function waitTaskRunning(c: Client, taskId: string, timeoutMs = 5000): Promise<void> {
  await poll(
    async () => {
      const { status } = await c.get(`/tasks/${taskId}`);
      const state = await c.get('/state');
      const current = state.body.current as { taskId?: string } | null;
      if (status === 202 || current?.taskId === taskId) return true;
      return null;
    },
    `task ${taskId} running`,
    timeoutMs,
  );
}

async function submittedCount(c: Client): Promise<number> {
  const { body } = await c.get('/state');
  return Number(body.metrics?.submitted ?? 0);
}

// ---------------------------------------------------------------------------
// Atomic plans
// ---------------------------------------------------------------------------

test('standalone four-step plan is accepted 202, runs in order and replays as duplicate', async () => {
  await withCoordinator(async (fixture, c) => {
    const live = await liveIdentity(c);
    const ids = nextIds();
    const steps = [0, 1, 2, 3].map((index) =>
      step(`${ids.planId}-s${index}`, 'inventory', {}),
    );
    const request = planBody(live, ids, steps);
    const accepted = await c.post('/plans', request);
    assert.equal(accepted.status, 202);
    assert.equal(accepted.body.planId, ids.planId);
    assert.equal(accepted.body.duplicate, false);
    assert.deepEqual(accepted.body.enforced, { priority: 3, origin: 'plan' });
    assert.equal(accepted.body.priority, 3);
    assert.equal(accepted.body.steps.length, 4);
    assert.equal(accepted.body.status, 'accepted');

    const done = await waitPlanTerminal(c, ids.planId);
    assert.equal(done.status, 'done');
    for (const entry of done.steps) assert.equal(entry.status, 'success');
    assert.equal(await submittedCount(c), 4);

    const replay = await c.post('/plans', request);
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(replay.body.planId, ids.planId);
    assert.equal(await submittedCount(c), 4, 'duplicate replay must not re-execute');

    const conflict = await c.post('/plans', {
      ...request,
      steps: [step(`${ids.planId}-s0`, 'inventory', {}), step(`${ids.planId}-s1`, 'inventory', {})],
    });
    assert.equal(conflict.status, 409);
    assert.match(conflict.body.reasons.join(' '), /different content/);
    assert.equal(fixture.harness.world.has('2,64,0'), true, 'rejected plans do nothing');
  });
});

test('five-step, duplicate-taskId, bad-params and non-last-follow plans are 400 and atomic', async () => {
  await withCoordinator(async (_fixture, c) => {
    const live = await liveIdentity(c);
    const ids = nextIds();
    const fiveSteps = [0, 1, 2, 3, 4].map((index) => step(`${ids.planId}-s${index}`));

    const five = await c.post('/plans', planBody(live, ids, fiveSteps));
    assert.equal(five.status, 400);
    assert.match(five.body.reasons.join(' '), /more than 4|1\.\.4|at most four/i);

    const duplicateIds = await c.post(
      '/plans',
      planBody(live, nextIds(), [step('same-id'), step('same-id')]),
    );
    assert.equal(duplicateIds.status, 400);
    assert.match(duplicateIds.body.reasons.join(' '), /duplicated/);

    const badParams = await c.post(
      '/plans',
      planBody(live, nextIds(), [step('bad-params', 'collect_blocks', { block: 'oak_log', count: 'many' })]),
    );
    assert.equal(badParams.status, 400);
    assert.match(badParams.body.reasons.join(' '), /count/);

    const followTail = await c.post(
      '/plans',
      planBody(live, nextIds(), [
        step('follow-s0', 'follow', { distance: 3 }),
        step('follow-s1', 'inventory', {}),
      ]),
    );
    assert.equal(followTail.status, 400);
    assert.match(followTail.body.reasons.join(' '), /durationMs/);

    assert.equal(await submittedCount(c), 0, 'no rejected plan may submit a task');
    const unknown = await c.get(`/plans/${ids.planId}`);
    assert.equal(unknown.body.status, 'unknown');
  });
});

test('expired, stale-session and stale-intent plans are 409', async () => {
  await withCoordinator(async (_fixture, c) => {
    const live = await liveIdentity(c);
    const expiredIds = nextIds();
    const expired = await c.post(
      '/plans',
      planBody(live, expiredIds, [step(`${expiredIds.planId}-s0`)], {
        expiresAt: Date.now() - 1000,
      }),
    );
    assert.equal(expired.status, 409);
    assert.equal(expired.body.code, 'stale');

    const staleIds = nextIds();
    const staleSession = await c.post(
      '/plans',
      planBody({ ...live, sessionId: 's-gone' }, staleIds, [step(`${staleIds.planId}-s0`)]),
    );
    assert.equal(staleSession.status, 409);
    assert.match(staleSession.body.reasons.join(' '), /stale session/);

    const intentIds = nextIds();
    const staleIntent = await c.post(
      '/plans',
      planBody({ ...live, intentRevision: live.intentRevision + 5 }, intentIds, [
        step(`${intentIds.planId}-s0`),
      ]),
    );
    assert.equal(staleIntent.status, 409);
    assert.match(staleIntent.body.reasons.join(' '), /stale intent/);
    assert.equal(await submittedCount(c), 0);
  });
});

test('unknown plan history returns the 200 unknown envelope', async () => {
  await withCoordinator(async (_fixture, c) => {
    const unknown = await c.get('/plans/plan-never-accepted');
    assert.equal(unknown.status, 200);
    assert.deepEqual(unknown.body, {
      schemaVersion: '1',
      planId: 'plan-never-accepted',
      status: 'unknown',
      steps: [],
      revision: 0,
    });
  });
});

// ---------------------------------------------------------------------------
// Command-bound plans
// ---------------------------------------------------------------------------

test('command-bound plan takes Player priority and refuses unclaimed or chat commands', async () => {
  await withCoordinator(async (fixture, c) => {
    const live = await liveIdentity(c);
    assert.notEqual(fixture.seededCommandId, null);
    const commandId = fixture.seededCommandId as number;
    const claim = await c.post(`/commands/${commandId}/claim`, {
      requestId: 'request-bound',
      sessionId: live.sessionId,
      intentRevision: live.intentRevision,
    });
    assert.equal(claim.status, 200);
    assert.equal(claim.body.command.kind, 'control');

    const ids = nextIds();
    const bound = await c.post('/plans', {
      ...planBody(live, ids, [step(`${ids.planId}-s0`)], { commandId }),
      requestId: 'request-bound',
    });
    assert.equal(bound.status, 202);
    assert.equal(bound.body.priority, 1);
    assert.deepEqual(bound.body.enforced, { priority: 1, origin: 'plan' });
    assert.equal(bound.body.commandId, commandId);
    await waitPlanTerminal(c, ids.planId);

    // Unclaimed control command cannot authorise a plan.
    const unclaimed = fixture.commands.append({
      kind: 'control',
      text: '另外一个没被领取的命令',
      from: fixture.hostPlayer,
      sessionId: fixture.scheduler.sessionId(),
      intentRevision: fixture.scheduler.intentRevision(),
    });
    const unclaimedPlan = nextIds();
    const refusedUnclaimed = await c.post(
      '/plans',
      planBody(live, unclaimedPlan, [step(`${unclaimedPlan.planId}-s0`)], {
        commandId: unclaimed.id,
      }),
    );
    assert.equal(refusedUnclaimed.status, 400);
    assert.match(refusedUnclaimed.body.reasons.join(' '), /not claimed/);

    // A claimed chat command is read-only and cannot bind a body plan.
    const chat = fixture.commands.append({
      kind: 'chat',
      text: '你好呀',
      from: fixture.hostPlayer,
      sessionId: fixture.scheduler.sessionId(),
      intentRevision: fixture.scheduler.intentRevision(),
    });
    const chatClaim = await c.post(`/commands/${chat.id}/claim`, {
      requestId: 'request-chat',
      sessionId: live.sessionId,
      intentRevision: live.intentRevision,
    });
    assert.equal(chatClaim.status, 200);
    const chatPlan = nextIds();
    const refusedChat = await c.post(
      '/plans',
      planBody(live, chatPlan, [step(`${chatPlan.planId}-s0`)], { commandId: chat.id }),
    );
    assert.equal(refusedChat.status, 400);
    assert.match(refusedChat.body.reasons.join(' '), /kind chat/);
  });
});

// ---------------------------------------------------------------------------
// `/task` compatibility endpoint over the real scheduler
// ---------------------------------------------------------------------------

test('/task forces Plan priority, runs, and replays the stored terminal result', async () => {
  await withCoordinator(async (fixture, c) => {
    const taskId = 'task-compat-real';
    const submitted = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'inventory',
      params: {},
    });
    assert.equal(submitted.status, 202);
    assert.deepEqual(submitted.body, {
      schemaVersion: '1',
      taskId,
      enforced: { priority: 3, origin: 'plan' },
    });

    const result = await waitTaskTerminal(c, taskId);
    assert.equal(result.taskId, taskId);
    assert.equal(result.skillId, 'inventory');
    assert.equal(result.status, 'success');
    assert.equal(result.result, undefined, 'the raw TaskResult must not be wrapped');

    const replay = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'inventory',
      params: {},
    });
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(replay.body.result.status, 'success');
    assert.equal(await submittedCount(c), 1);

    const conflict = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'collect_blocks',
      params: { block: 'oak_log' },
    });
    assert.equal(conflict.status, 409);
    assert.equal(await submittedCount(c), 1);

    const invalid = await c.post('/task', {
      schemaVersion: '1',
      taskId: 'task-invalid',
      skillId: 'inventory',
      priority: 1,
    });
    assert.equal(invalid.status, 400);
  });
});

test('/task in-flight duplicate reports state and cancellation wins before terminal', async () => {
  await withCoordinator(async (_fixture, c) => {
    const taskId = 'task-long-follow';
    const started = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'follow',
      params: { durationMs: 60000 },
    });
    assert.equal(started.status, 202);
    await waitTaskRunning(c, taskId);

    const inFlight = await c.get(`/tasks/${taskId}`);
    assert.equal(inFlight.status, 202);
    assert.equal(inFlight.body.state, 'in_flight');

    const replay = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'follow',
      params: { durationMs: 60000 },
    });
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(replay.body.state, 'in_flight');

    const cancelled = await c.post('/cancel', { taskId, reason: 'test stop' });
    assert.equal(cancelled.status, 200);
    assert.equal(cancelled.body.ok, true);
    const terminal = await waitTaskTerminal(c, taskId);
    assert.equal(terminal.status, 'cancelled');
  });
});

test('/tasks/:id reports 410 after the result body expires, identity survives', async () => {
  const clock = { now: Date.now() };
  await withCoordinator(
    async (_fixture, c) => {
      const taskId = 'task-ttl';
      const submitted = await c.post('/task', {
        schemaVersion: '1',
        taskId,
        skillId: 'inventory',
        params: {},
      });
      assert.equal(submitted.status, 202);
      const terminal = await waitTaskTerminal(c, taskId);
      assert.equal(terminal.status, 'success');

      clock.now += 10_000;
      const expired = await c.get(`/tasks/${taskId}`);
      assert.equal(expired.status, 410);
      assert.equal(expired.body.error, 'result expired');
      assert.equal(expired.body.taskId, taskId);

      const replay = await c.post('/task', {
        schemaVersion: '1',
        taskId,
        skillId: 'inventory',
        params: {},
      });
      assert.equal(replay.status, 200);
      assert.equal(replay.body.duplicate, true);
      assert.equal(replay.body.state, 'expired');

      const unknown = await c.get('/tasks/task-unknown-id');
      assert.equal(unknown.status, 404);
      assert.deepEqual(unknown.body, { error: 'unknown task', taskId: 'task-unknown-id' });
    },
    { resultTtlMs: 50, ledgerNow: () => clock.now },
  );
});

// ---------------------------------------------------------------------------
// End-to-end chain (also what the Python cross-language test does)
// ---------------------------------------------------------------------------

test('claim control command -> two-step plan -> done -> events show task_end and plan_end', async () => {
  await withCoordinator(async (fixture, c) => {
    const live = await liveIdentity(c);
    const commandId = fixture.seededCommandId as number;
    const claim = await c.post(`/commands/${commandId}/claim`, {
      requestId: 'request-e2e',
      sessionId: live.sessionId,
      intentRevision: live.intentRevision,
    });
    assert.equal(claim.status, 200);
    const ids = nextIds();
    const request = {
      ...planBody(
        live,
        ids,
        [
          step(`${ids.planId}-s0`, 'collect_blocks', { block: 'oak_log', count: 2 }),
          step(`${ids.planId}-s1`, 'inventory', {}),
        ],
        { commandId },
      ),
      requestId: 'request-e2e',
    };
    const accepted = await c.post('/plans', request);
    assert.equal(accepted.status, 202);

    const done = await waitPlanTerminal(c, ids.planId);
    assert.equal(done.status, 'done');
    assert.equal(done.steps[0].status, 'success');
    assert.deepEqual(done.steps[0].result.metrics, { collected: 2, requested: 2 });
    assert.equal(done.steps[1].status, 'success');
    const stacks = done.steps[1].result.data.stacks as { name: string; count: number }[];
    const logs = stacks.find((stack) => stack.name === 'oak_log');
    assert.equal(logs?.count, 3, 'one seeded log plus two collected');

    const observation = await c.get('/observation');
    const observedLogs = (observation.body.inventory as { name: string; count: number }[]).find(
      (stack) => stack.name === 'oak_log',
    );
    assert.equal(observedLogs?.count, 3);

    const events = await c.get('/events?after=0');
    assert.equal(events.status, 200);
    const kinds = (events.body.events as { kind: string }[]).map((event) => event.kind);
    assert.deepEqual(kinds, ['task_end', 'task_end', 'plan_end']);
    const planEnd = (events.body.events as any[]).find((event) => event.kind === 'plan_end');
    assert.equal(planEnd.planId, ids.planId);
    assert.equal(planEnd.planStatus, 'done');
    assert.equal(events.body.nextCursor, 3);
    assert.equal(events.body.gap, false);

    const tail = await c.get('/events?after=3');
    assert.deepEqual(tail.body.events, []);
    const gap = await c.get('/events?after=999999');
    assert.equal(gap.body.gap, true);
  });
});

// ---------------------------------------------------------------------------
// Cancel precedence and fault clear over the real scheduler
// ---------------------------------------------------------------------------

test('cancel prefers planId and cancels the running plan without waiting for its tail', async () => {
  await withCoordinator(async (_fixture, c) => {
    const live = await liveIdentity(c);
    const ids = nextIds();
    const request = planBody(live, ids, [
      step(`${ids.planId}-s0`, 'follow', { distance: 3, durationMs: 60000 }),
      step(`${ids.planId}-s1`, 'inventory', {}),
    ]);
    const accepted = await c.post('/plans', request);
    assert.equal(accepted.status, 202);
    await waitTaskRunning(c, `${ids.planId}-s0`);

    // Wrong identity is checked before anything is cancelled.
    const stale = await c.post('/cancel', {
      planId: ids.planId,
      intentRevision: live.intentRevision + 1,
    });
    assert.equal(stale.status, 409);
    assert.match(stale.body.reasons.join(' '), /stale intentRevision/);

    const cancelled = await c.post('/cancel', {
      planId: ids.planId,
      taskId: `${ids.planId}-s0`,
      reason: 'host said stop',
      sessionId: live.sessionId,
      intentRevision: live.intentRevision,
    });
    assert.equal(cancelled.status, 200);
    assert.equal(cancelled.body.target, 'plan');
    assert.equal(cancelled.body.planId, ids.planId);

    const plan = await c.get(`/plans/${ids.planId}`);
    assert.equal(plan.body.status, 'cancelled');
    assert.equal(plan.body.steps[0].status, 'cancelled');
    assert.equal(plan.body.steps[1].status, 'cancelled');

    const firstTask = await waitTaskTerminal(c, `${ids.planId}-s0`);
    assert.equal(firstTask.status, 'cancelled');

    const unknownPlan = await c.post('/cancel', { planId: 'plan-never' });
    assert.equal(unknownPlan.status, 404);
    const unknownTask = await c.post('/cancel', { taskId: 'task-never' });
    assert.equal(unknownTask.status, 404);
  });
});

test('fault/clear refuses while the body is busy and succeeds once idle', async () => {
  await withCoordinator(async (_fixture, c) => {
    const taskId = 'task-fault-clear';
    const started = await c.post('/task', {
      schemaVersion: '1',
      taskId,
      skillId: 'follow',
      params: { durationMs: 60000 },
    });
    assert.equal(started.status, 202);
    await waitTaskRunning(c, taskId);

    const busy = await c.post('/fault/clear', { reason: 'operator' });
    assert.equal(busy.status, 409);
    assert.equal(busy.body.ok, false);
    assert.match(busy.body.reasons.join(' '), /still active/);

    const cancelled = await c.post('/cancel', { taskId, reason: 'stop for fault clear' });
    assert.equal(cancelled.status, 200);
    await waitTaskTerminal(c, taskId);

    const cleared = await poll(
      async () => {
        const response = await c.post('/fault/clear', { reason: 'operator' });
        return response.status === 200 ? response.body : null;
      },
      'fault clear to succeed once idle',
      5000,
    );
    assert.equal(cleared.ok, true);
    assert.equal(cleared.cleared, true);
  });
});

// ---------------------------------------------------------------------------
// Real catalogue / candidates / say over the fixture
// ---------------------------------------------------------------------------

test('real catalogue diagnoses reflect preconditions without hiding skills', async () => {
  await withCoordinator(async (_fixture, c) => {
    const { status, body } = await c.get('/skills?all=1');
    assert.equal(status, 200);
    assert.deepEqual(
      body.skills.map((skill: any) => skill.id),
      ['inventory', 'collect_blocks', 'follow'],
    );
    const diagnoses = new Map<string, any>(
      (body.diagnoses as any[]).map((entry) => [entry.skillId, entry]),
    );
    assert.equal(diagnoses.get('inventory').ok, true);
    assert.equal(diagnoses.get('follow').ok, true);
    assert.equal(diagnoses.get('collect_blocks').ok, false);
    assert.match(diagnoses.get('collect_blocks').reasons.join(' '), /missing parameter: block/);
  });
});

test('real candidates bind defaults and preconditions without executing a skill', async () => {
  await withCoordinator(async (_fixture, c) => {
    const bound = await c.post('/candidates', {
      bindings: { collect_blocks: { block: 'oak_log' } },
    });
    assert.equal(bound.status, 200);
    assert.equal(bound.body.candidates.length, 1);
    const candidate = bound.body.candidates[0];
    assert.equal(candidate.params.count, 2);
    assert.equal(candidate.params.radius, 48);
    assert.equal(candidate.ok, true);
    assert.equal(await submittedCount(c), 0);

    const unbindable = await c.post('/candidates', {
      bindings: { collect_blocks: { count: 3 } },
    });
    assert.equal(unbindable.status, 200);
    assert.equal(unbindable.body.candidates.length, 0);
    assert.equal(unbindable.body.rejected.length, 1);

    const all = await c.get('/candidates');
    assert.equal(all.body.candidates.length, 2);
    assert.equal(all.body.rejected.length, 1);
    assert.equal(all.body.diagnoses.length, 3);
  });
});

test('say sends through the bot chat once and dedupes by messageId', async () => {
  await withCoordinator(async (fixture, c) => {
    const live = await liveIdentity(c);
    const payload = {
      text: '  准备好了  ',
      messageId: 'msg-say-1',
      sessionId: live.sessionId,
      intentRevision: live.intentRevision,
    };
    const first = await c.post('/say', payload);
    assert.equal(first.status, 200);
    assert.equal(first.body.duplicate, false);
    assert.deepEqual(fixture.harness.calls.chat, ['准备好了']);

    const replay = await c.post('/say', payload);
    assert.equal(replay.status, 200);
    assert.equal(replay.body.duplicate, true);
    assert.equal(fixture.harness.calls.chat.length, 1);

    const conflict = await c.post('/say', { ...payload, text: '改主意了' });
    assert.equal(conflict.status, 409);

    const slash = await c.post('/say', { text: '/op Companion' });
    assert.equal(slash.status, 400);
    const control = await c.post('/say', { text: 'a\u0001b' });
    assert.equal(control.status, 400);
  });
});
