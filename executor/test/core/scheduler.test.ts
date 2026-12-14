import { test } from 'node:test';
import { Vec3 } from 'vec3';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import type { FakeBotHarness } from '../helpers/fakeBot.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import type { SchedulerDeps } from '../../src/core/scheduler.js';
import type {
  Observation,
  SkillContext,
  SkillDefinition,
  SkillRunResult,
  TaskSubmission,
} from '../../src/core/types.js';

const observation = (() => ({}) as unknown as Observation);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(predicate: () => boolean, timeoutMs = 2000, label = 'condition'): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${label}`);
    await sleep(2);
  }
}

function testSkill(
  overrides: Partial<SkillDefinition<Record<string, unknown>>> & { id: string },
): SkillDefinition<Record<string, unknown>> {
  const { id, ...rest } = overrides;
  const base: SkillDefinition<Record<string, unknown>> = {
    id,
    title: id,
    description: `${id} test skill`,
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    run: async () => ({ ok: true }),
  };
  return { ...base, ...rest };
}

function sleepSkill(id: string, ms: number, interruptible = true): SkillDefinition<any> {
  return testSkill({
    id,
    interruptible,
    run: async () => {
      await sleep(ms);
      return { ok: true };
    },
  });
}

/** Resolves `{ok:false}` when aborted, so a stop is confirmed quickly. */
function abortableSkill(id: string, ms = 5000, interruptible = true): SkillDefinition<any> {
  return testSkill({
    id,
    interruptible,
    run: (_ctx, _params, signal) =>
      new Promise<SkillRunResult>((resolve) => {
        const timer = setTimeout(() => resolve({ ok: true }), ms);
        signal.addEventListener(
          'abort',
          () => {
            clearTimeout(timer);
            resolve({ ok: false, reason: 'aborted' });
          },
          { once: true },
        );
      }),
  });
}

function labelledSkill(order: string[]): SkillDefinition<any> {
  return testSkill({
    id: 'work',
    run: async (_ctx, params) => {
      const label = String(params.label);
      order.push(`start:${label}`);
      await sleep(Number(params.ms ?? 5));
      order.push(`end:${label}`);
      return { ok: true };
    },
  });
}

interface Rig {
  fake: FakeBotHarness;
  scheduler: TaskScheduler;
}

function makeRig(
  skills: SkillDefinition<any>[],
  opts: { cleanupMs?: number; idleCheck?: () => boolean | Promise<boolean>; now?: () => number } = {},
): Rig {
  const fake = createFakeBot();
  const byId = new Map<string, SkillDefinition<any>>(skills.map((skill) => [skill.id, skill]));
  const deps: SchedulerDeps = {
    bot: fake.bot,
    hostPlayer: 'Owner',
    observation,
    cleanupMs: opts.cleanupMs ?? 300,
    skillLookup: (id: string) => byId.get(id),
    log: () => {},
  };
  if (opts.idleCheck) deps.idleCheck = opts.idleCheck;
  if (opts.now) deps.now = opts.now;
  return { fake, scheduler: new TaskScheduler(deps) };
}

function sub(taskId: string, skillId: string, extra: Partial<TaskSubmission> = {}): TaskSubmission {
  return { taskId, skillId, params: {}, priority: 3, origin: 'plan', ...extra };
}

test('scheduler: same-priority submissions run FIFO', async () => {
  const order: string[] = [];
  const { scheduler } = makeRig([labelledSkill(order)]);
  assert.deepEqual(scheduler.submit(sub('a', 'work', { params: { label: 'a', ms: 20 } })), { accepted: true });
  scheduler.submit(sub('b', 'work', { params: { label: 'b', ms: 5 } }));
  scheduler.submit(sub('c', 'work', { params: { label: 'c', ms: 5 } }));
  assert.equal(scheduler.state().current?.taskId, 'a');
  assert.equal(scheduler.state().queueDepth, 2);

  await waitFor(() => scheduler.result('c') !== null, 3000, 'c terminal');
  assert.deepEqual(order, ['start:a', 'end:a', 'start:b', 'end:b', 'start:c', 'end:c']);
  assert.equal(scheduler.state().queueDepth, 0);
  assert.equal(scheduler.state().current, null);
  assert.equal(scheduler.state().metrics['submitted'], 3);
  assert.equal(scheduler.state().metrics['succeeded'], 3);
});

test('scheduler: lower priority number preempts and the preempted task is never retried', async () => {
  const { scheduler } = makeRig([abortableSkill('slow', 5000), sleepSkill('quick', 5)]);
  assert.equal(scheduler.submit(sub('plan-task', 'slow')).accepted, true);
  assert.equal(scheduler.state().current?.taskId, 'plan-task');
  const preempt = scheduler.submit(sub('player-task', 'quick', { priority: 1, origin: 'player' }));
  assert.equal(preempt.accepted, true);

  await waitFor(() => scheduler.result('player-task') !== null, 3000, 'player task');
  await waitFor(() => scheduler.result('plan-task') !== null, 3000, 'preempted task');
  assert.equal(scheduler.result('plan-task')?.status, 'preempted');
  assert.equal(scheduler.result('player-task')?.status, 'success');
  assert.equal(scheduler.state().metrics['preempted'], 1);
  assert.equal(scheduler.state().current, null);
});

test('scheduler: public submit clamps plan priority to 3 and rejects other mismatches', async () => {
  const { scheduler } = makeRig([abortableSkill('hold', 5000), sleepSkill('quick', 5)]);

  const clamped = scheduler.submit(sub('raised', 'hold', { priority: 1 }));
  assert.equal(clamped.accepted, true);
  assert.equal(scheduler.state().current?.priority, 3, 'plan origin cannot raise priority');

  const playerWrong = scheduler.submit(sub('p', 'quick', { priority: 3, origin: 'player' }));
  assert.equal(playerWrong.accepted, false);
  if (!playerWrong.accepted) assert.match(playerWrong.reasons.join(';'), /player origin must use priority 1/);

  const reflexWrong = scheduler.submit(sub('r', 'quick', { priority: 1, origin: 'reflex' }));
  assert.equal(reflexWrong.accepted, false);
  if (!reflexWrong.accepted) assert.match(reflexWrong.reasons.join(';'), /priority 0/);

  const arbiterWrong = scheduler.submit(sub('arb', 'quick', { priority: 0, origin: 'arbiter' }));
  assert.equal(arbiterWrong.accepted, false);

  scheduler.cancel({ taskId: 'raised', reason: 'test cleanup' });
  await waitFor(() => scheduler.result('raised') !== null);
});

test('scheduler: reflex at-or-below queues instead of preempting a non-interruptible task', async () => {
  const { scheduler } = makeRig([abortableSkill('hold', 5000, false), sleepSkill('reflex', 5)]);
  scheduler.submit(sub('hold', 'hold'));
  assert.equal(scheduler.state().current?.taskId, 'hold');

  const reflex = scheduler.submit(sub('r1', 'reflex', { priority: 0, origin: 'reflex', interrupt: 'at-or-below' }));
  assert.equal(reflex.accepted, true);
  assert.equal(scheduler.state().current?.taskId, 'hold');
  assert.equal(scheduler.state().queueDepth, 1);
  await sleep(20);
  assert.equal(scheduler.state().current?.taskId, 'hold', 'must not preempt a non-interruptible task');

  scheduler.cancel({ taskId: 'hold', reason: 'release' });
  await waitFor(() => scheduler.result('r1') !== null, 3000, 'queued reflex');
  assert.equal(scheduler.result('r1')?.status, 'success');
});

test('scheduler: reflex interrupt=all preempts a non-interruptible running task', async () => {
  const { scheduler } = makeRig([abortableSkill('hold', 5000, false), sleepSkill('reflex', 5)]);
  scheduler.submit(sub('hold', 'hold'));
  const reflex = scheduler.submit(sub('r1', 'reflex', { priority: 0, origin: 'reflex', interrupt: 'all' }));
  assert.equal(reflex.accepted, true);
  await waitFor(() => scheduler.result('r1') !== null);
  assert.equal(scheduler.result('r1')?.status, 'success');
  assert.equal(scheduler.result('hold')?.status, 'preempted');
});

test('scheduler: reflex at-or-below cannot preempt a Player task', async () => {
  const { scheduler } = makeRig([abortableSkill('player-work', 5000), sleepSkill('reflex', 5)]);
  scheduler.submit(sub('player-work', 'player-work', { priority: 1, origin: 'player' }));
  const reflex = scheduler.submit(sub('r1', 'reflex', { priority: 0, origin: 'reflex' }));
  assert.equal(reflex.accepted, true);
  assert.equal(scheduler.state().current?.taskId, 'player-work');
  assert.equal(scheduler.state().queueDepth, 1);
  scheduler.cancel({ taskId: 'player-work', reason: 'release' });
  await waitFor(() => scheduler.result('r1') !== null);
  assert.equal(scheduler.result('r1')?.status, 'success');
});

test('scheduler: unknown skill, stale identity and failed preconditions are unavailable', () => {
  const blocked = testSkill({
    id: 'blocked',
    preconditions: () => ({ ok: false, reasons: ['need a pickaxe'] }),
  });
  const { scheduler } = makeRig([blocked]);
  const unknown = scheduler.submit(sub('u', 'missing'));
  assert.equal(unknown.accepted, false);
  if (!unknown.accepted) {
    assert.equal(unknown.status, 'unavailable');
    assert.match(unknown.reasons.join(';'), /unknown skill/);
  }
  const precondition = scheduler.submit(sub('b', 'blocked'));
  assert.equal(precondition.accepted, false);
  if (!precondition.accepted) assert.match(precondition.reasons.join(';'), /need a pickaxe/);

  const stale = scheduler.submit(sub('s', 'blocked', { sessionId: 's-old' }));
  assert.equal(stale.accepted, false);
  if (!stale.accepted) assert.match(stale.reasons.join(';'), /stale session/);

  const badTimeout = scheduler.submit(sub('t', 'blocked', { timeoutMs: 0 }));
  assert.equal(badTimeout.accepted, false);
});

test('scheduler: cancel waits for a tracked raw native operation before writing the terminal', async () => {
  const fake = createFakeBot();
  fake.script.digMs = 30;
  fake.setBlock('stone', { x: 2, y: 64, z: 0 });
  const digSkill = testSkill({
    id: 'dig',
    cleanupMs: 500,
    run: async (ctx) => {
      const block = ctx.bot.blockAt(new Vec3(2, 64, 0));
      assert.ok(block);
      void ctx.track!(ctx.bot.dig(block), 'dig');
      return { ok: true };
    },
  });
  const byId = new Map<string, SkillDefinition<any>>([[digSkill.id, digSkill]]);
  const scheduler = new TaskScheduler({
    bot: fake.bot,
    hostPlayer: 'Owner',
    observation,
    cleanupMs: 500,
    skillLookup: (id) => byId.get(id),
    log: () => {},
  });
  let terminalAt = 0;
  let terminalCount = 0;
  scheduler.onTaskEnd((result) => {
    if (result.taskId === 'dig-1') {
      terminalAt = Date.now();
      terminalCount += 1;
    }
  });
  scheduler.submit(sub('dig-1', 'dig'));
  scheduler.cancel({ taskId: 'dig-1', reason: 'stop now' });
  await waitFor(() => scheduler.result('dig-1') !== null);
  const result = scheduler.result('dig-1');
  assert.equal(result?.status, 'cancelled');
  assert.equal(terminalCount, 1);

  const op = fake.rawOps[0];
  assert.ok(op, 'raw native op was started');
  assert.ok(op.endedAt, 'raw native op ended before the terminal write');
  assert.ok(terminalAt >= (op.endedAt ?? 0), `terminal ${terminalAt} pre-dates raw op end ${op.endedAt}`);
  assert.equal(scheduler.state().bodyOperations, 0);
  assert.ok((result?.durationMs ?? 0) >= 20, `expected to wait for the 30ms dig (${result?.durationMs}ms)`);
});

test('scheduler: a late successful run resolution never overwrites cancelled', async () => {
  const late = testSkill({
    id: 'late',
    run: async () => {
      await sleep(25);
      return { ok: true };
    },
  });
  const { scheduler } = makeRig([late]);
  const terminals: string[] = [];
  scheduler.onTaskEnd((result) => terminals.push(result.status));
  scheduler.submit(sub('late-1', 'late'));
  scheduler.cancel({ taskId: 'late-1', reason: 'stop' });
  await waitFor(() => scheduler.result('late-1') !== null);
  assert.equal(scheduler.result('late-1')?.status, 'cancelled');
  await sleep(60);
  assert.equal(scheduler.result('late-1')?.status, 'cancelled');
  assert.deepEqual(terminals, ['cancelled']);
});

test('scheduler: unconfirmed stop yields STOP_TIMEOUT, unknown effects and fault', async () => {
  const stuck = testSkill({
    id: 'stuck',
    cleanupMs: 10,
    run: () => new Promise<SkillRunResult>(() => undefined),
  });
  const queued = sleepSkill('queued', 5);
  const { scheduler } = makeRig([stuck, queued], { cleanupMs: 20 });
  scheduler.submit(sub('stuck-1', 'stuck'));
  scheduler.submit(sub('queued-1', 'queued'));
  scheduler.cancel({ taskId: 'stuck-1', reason: 'stop' });

  await waitFor(
    () => scheduler.result('stuck-1') !== null && scheduler.result('queued-1') !== null,
    3000,
    'STOP_TIMEOUT terminals',
  );
  const current = scheduler.result('stuck-1');
  assert.equal(current?.status, 'timeout');
  assert.equal(current?.effectState, 'unknown');
  const rejected = scheduler.result('queued-1');
  assert.equal(rejected?.status, 'unavailable');
  assert.equal(rejected?.effectState, 'known');
  assert.equal(rejected?.durationMs, 0);

  const state = scheduler.state();
  assert.equal(state.state, 'fault');
  assert.equal(state.faults[0]?.code, 'STOP_TIMEOUT');
  assert.ok((state.metrics['stopTimeouts'] ?? 0) >= 1);

  const blocked = scheduler.submit(sub('after', 'queued'));
  assert.equal(blocked.accepted, false);
  if (!blocked.accepted) assert.match(blocked.reasons.join(';'), /faulted/);
});

test('scheduler: clearFault refuses while a skill run is pending and succeeds once idle', async () => {
  const slowStuck = testSkill({
    id: 'slow-stuck',
    cleanupMs: 10,
    run: () => new Promise<SkillRunResult>((resolve) => setTimeout(() => resolve({ ok: true }), 80)),
  });
  const { scheduler } = makeRig([slowStuck], { cleanupMs: 20 });
  scheduler.submit(sub('s1', 'slow-stuck'));
  scheduler.cancel({ taskId: 's1', reason: 'stop' });
  await waitFor(() => scheduler.result('s1') !== null, 3000, 'stop timeout');
  assert.equal(scheduler.result('s1')?.status, 'timeout');
  assert.equal(scheduler.state().state, 'fault');

  const refused = scheduler.clearFault('too early');
  assert.equal(refused.ok, false);
  assert.ok(refused.reasons.some((reason) => /run promise/.test(reason)), refused.reasons.join('; '));

  await sleep(120);
  const cleared = scheduler.clearFault('idle now');
  assert.equal(cleared.ok, true, cleared.reasons.join('; '));
  assert.equal(scheduler.state().state, 'idle');
  assert.deepEqual(scheduler.state().faults, []);
  const accepted = scheduler.submit(sub('s2', 'slow-stuck'));
  assert.equal(accepted.accepted, true);
  scheduler.cancel({ taskId: 's2', reason: 'cleanup' });
});

test('scheduler: beginSession rejects old writes and cancels the running task', async () => {
  const hold = abortableSkill('hold', 5000);
  const quick = sleepSkill('quick', 5);
  const { scheduler } = makeRig([hold, quick]);
  const oldSession = scheduler.sessionId();
  scheduler.submit(sub('h1', 'hold'));
  const newSession = scheduler.beginSession('respawn');
  assert.notEqual(newSession, oldSession);
  assert.match(newSession, /^s-\d+$/);

  await waitFor(() => scheduler.result('h1') !== null);
  assert.equal(scheduler.result('h1')?.status, 'cancelled');
  assert.equal(scheduler.result('h1')?.cancelReason, 'session-change');

  const stale = scheduler.submit(sub('old-write', 'quick', { sessionId: oldSession }));
  assert.equal(stale.accepted, false);
  if (!stale.accepted) assert.match(stale.reasons.join(';'), /stale session/);

  const fresh = scheduler.submit(sub('new-write', 'quick', { sessionId: newSession }));
  assert.equal(fresh.accepted, true);
  await waitFor(() => scheduler.result('new-write') !== null);
  assert.equal(scheduler.result('new-write')?.status, 'success');
});

test('scheduler: beginSession never clears a fault', async () => {
  const stuck = testSkill({
    id: 'stuck',
    cleanupMs: 10,
    run: () => new Promise<SkillRunResult>(() => undefined),
  });
  const { scheduler } = makeRig([stuck], { cleanupMs: 20 });
  scheduler.submit(sub('stuck', 'stuck'));
  scheduler.cancel({ taskId: 'stuck', reason: 'stop' });
  await waitFor(() => scheduler.state().state === 'fault', 3000, 'fault');

  const freshSession = scheduler.beginSession('dimension change');
  assert.equal(scheduler.state().state, 'fault');
  assert.equal(scheduler.state().sessionId, freshSession);
  const blocked = scheduler.submit(sub('after', 'stuck', { sessionId: freshSession }));
  assert.equal(blocked.accepted, false);
  if (!blocked.accepted) assert.match(blocked.reasons.join(';'), /faulted/);
  assert.equal(scheduler.clearFault('still stuck').ok, false);
});

test('scheduler: beginIntent bumps the revision and stop cancels running plus queued work', async () => {
  const hold = abortableSkill('hold', 5000);
  const quick = sleepSkill('quick', 5);
  const { scheduler } = makeRig([hold, quick]);
  scheduler.submit(sub('hold', 'hold'));
  scheduler.submit(sub('next', 'quick'));
  const before = scheduler.intentRevision();
  const after = scheduler.beginIntent('host said stop', 'stop');
  assert.equal(after, before + 1);
  assert.equal(scheduler.intentRevision(), after);

  await waitFor(
    () => scheduler.result('hold') !== null && scheduler.result('next') !== null,
    3000,
    'stop cancelled everything',
  );
  assert.equal(scheduler.result('hold')?.status, 'cancelled');
  assert.equal(scheduler.result('next')?.status, 'cancelled');
  assert.equal(scheduler.state().queueDepth, 0);

  const stale = scheduler.submit(sub('stale', 'quick', { intentRevision: before }));
  assert.equal(stale.accepted, false);
  if (!stale.accepted) assert.match(stale.reasons.join(';'), /stale intent revision/);

  const fresh = scheduler.submit(sub('fresh', 'quick', { intentRevision: after }));
  assert.equal(fresh.accepted, true);
  await waitFor(() => scheduler.result('fresh') !== null);
});

test('scheduler: a terminal listener may submit safely without losing state', async () => {
  const quick = sleepSkill('quick', 5);
  const { scheduler } = makeRig([quick]);
  let resubmitted = false;
  scheduler.onTaskEnd((result) => {
    if (result.taskId === 'first' && !resubmitted) {
      resubmitted = true;
      assert.equal(scheduler.submit(sub('second', 'quick')).accepted, true);
    }
  });
  scheduler.submit(sub('first', 'quick'));
  await waitFor(
    () => scheduler.result('first') !== null && scheduler.result('second') !== null,
    3000,
    'both terminal',
  );
  assert.equal(scheduler.result('first')?.status, 'success');
  assert.equal(scheduler.result('second')?.status, 'success');
  assert.equal(scheduler.state().state, 'idle');
  assert.equal(scheduler.state().current, null);
});

test('scheduler: watchdog timeout writes exactly one terminal state', async () => {
  const slow = testSkill({
    id: 'slow',
    run: async () => {
      await sleep(60);
      return { ok: true };
    },
  });
  const { scheduler } = makeRig([slow], { cleanupMs: 300 });
  const statuses: string[] = [];
  scheduler.onTaskEnd((result) => {
    if (result.taskId === 't-timeout') statuses.push(result.status);
  });
  scheduler.submit(sub('t-timeout', 'slow', { timeoutMs: 10 }));
  await waitFor(() => scheduler.result('t-timeout') !== null);
  assert.equal(scheduler.result('t-timeout')?.status, 'timeout');
  assert.equal(scheduler.result('t-timeout')?.effectState, 'known');

  await sleep(120);
  assert.deepEqual(statuses, ['timeout']);
  assert.equal(scheduler.result('t-timeout')?.status, 'timeout');
  assert.equal(scheduler.state().metrics['timeouts'], 1);
  assert.equal(scheduler.state().current, null);
});

test('scheduler: native-op accounting is per ownership token', async () => {
  const captured: { ctx: SkillContext | null } = { ctx: null };
  const skillA = testSkill({
    id: 'a',
    run: (ctx, _params, signal) => {
      captured.ctx = ctx;
      return new Promise<SkillRunResult>((resolve) => {
        signal.addEventListener('abort', () => resolve({ ok: false, reason: 'aborted' }), { once: true });
      });
    },
  });
  let resolveB: (() => void) | null = null;
  const skillB = testSkill({
    id: 'b',
    run: async (ctx) => {
      await ctx.track!(
        new Promise<void>((resolve) => {
          resolveB = resolve;
        }),
        'b-native',
      );
      return { ok: true };
    },
  });
  const { scheduler } = makeRig([skillA, skillB]);
  scheduler.submit(sub('a1', 'a'));
  assert.ok(captured.ctx, 'skill A started');
  const tokenA = scheduler.ownership.current();
  scheduler.submit(sub('b1', 'b', { priority: 1, origin: 'player' }));
  await waitFor(() => scheduler.state().current?.taskId === 'b1', 3000, 'b1 running');
  assert.equal(scheduler.result('a1')?.status, 'preempted');
  assert.equal(scheduler.ownership.holds(tokenA), false);
  assert.equal(scheduler.state().bodyOperations, 1);

  let resolveLate: (() => void) | null = null;
  void captured.ctx!.track!(
    new Promise<void>((resolve) => {
      resolveLate = resolve;
    }),
    'late-a-native',
  );
  assert.equal(scheduler.state().bodyOperations, 2);
  resolveLate!();
  await waitFor(() => scheduler.state().bodyOperations === 1, 1000, 'late op settled');
  assert.equal(scheduler.result('b1'), null, 'b1 is still running');

  resolveB!();
  await waitFor(() => scheduler.result('b1') !== null);
  assert.equal(scheduler.result('b1')?.status, 'success');
  await waitFor(() => scheduler.state().bodyOperations === 0, 1000, 'all ops settled');
});

test('scheduler: reserveTaskIds is atomic and conflicts with used identities', async () => {
  const quick = sleepSkill('quick', 5);
  const { scheduler } = makeRig([quick]);
  assert.deepEqual(scheduler.reserveTaskIds(['x', 'y']), { ok: true, conflicts: [] });
  assert.deepEqual(scheduler.reserveTaskIds(['y', 'z']), { ok: false, conflicts: ['y'] });
  // `z` was not reserved by the failed batch, so the retry succeeds.
  assert.deepEqual(scheduler.reserveTaskIds(['z']), { ok: true, conflicts: [] });
  assert.equal(scheduler.reserveTaskIds(['d', 'd']).ok, false);
  assert.equal(scheduler.reserveTaskIds([]).ok, false);

  const used = scheduler.submit(sub('z', 'quick'));
  assert.equal(used.accepted, true);
  await waitFor(() => scheduler.result('z') !== null);
  assert.deepEqual(scheduler.reserveTaskIds(['z']).conflicts, ['z']);
});

test('scheduler: events carry monotonic cursors, gaps and plan_end', async () => {
  const quick = sleepSkill('quick', 5);
  const { scheduler } = makeRig([quick]);
  scheduler.submit(sub('e1', 'quick'));
  await waitFor(() => scheduler.result('e1') !== null);
  scheduler.submit(sub('e2', 'quick'));
  await waitFor(() => scheduler.result('e2') !== null);
  const planEnds: string[] = [];
  scheduler.onPlanEnd((planId, status) => planEnds.push(`${planId}:${status}`));
  scheduler.notePlanEnd('plan-1', 'done');

  const page = scheduler.eventsAfter(0);
  assert.equal(page.gap, false);
  assert.deepEqual(
    page.events.map((event) => event.kind),
    ['task_end', 'task_end', 'plan_end'],
  );
  assert.deepEqual(
    page.events.map((event) => event.cursor),
    [1, 2, 3],
  );
  assert.equal(page.events[2]?.planStatus, 'done');
  assert.equal(page.nextCursor, 3);
  assert.deepEqual(planEnds, ['plan-1:done']);

  const limited = scheduler.eventsAfter(0, 1);
  assert.equal(limited.events.length, 1);
  assert.equal(limited.nextCursor, 1);

  const ahead = scheduler.eventsAfter(999);
  assert.equal(ahead.gap, true);
  assert.equal(ahead.nextCursor, 3);
  assert.throws(() => scheduler.eventsAfter(-1), TypeError);
});

test('scheduler: cancel by planId cancels current and queued tasks', async () => {
  const hold = abortableSkill('hold', 5000);
  const queued = sleepSkill('queued', 5);
  const { scheduler } = makeRig([hold, queued]);
  scheduler.submit(sub('hold', 'hold', { planId: 'plan-x' }));
  scheduler.submit(sub('queued', 'queued', { planId: 'plan-x' }));

  const outcome = scheduler.cancel({ planId: 'plan-x', reason: 'plan cancelled' });
  assert.equal(outcome.ok, true);
  assert.equal(outcome.stale, false);
  assert.deepEqual(outcome.cancelled.sort(), ['hold', 'queued']);

  await waitFor(() => scheduler.result('hold') !== null, 3000, 'hold terminal');
  assert.equal(scheduler.result('hold')?.status, 'cancelled');
  const queuedResult = scheduler.result('queued');
  assert.equal(queuedResult?.status, 'cancelled');
  assert.equal(queuedResult?.durationMs, 0);
  assert.equal(queuedResult?.effectState, 'known');

  const stale = scheduler.cancel({ taskId: 'anything', sessionId: 'old-session' });
  assert.equal(stale.stale, true);
  const miss = scheduler.cancel({ taskId: 'no-such-task' });
  assert.equal(miss.ok, false);
});

test('scheduler: a stop waits for the raw skill cancel promise', async () => {
  let cancelStarted = false;
  let cancelEndedAt = 0;
  const skill = testSkill({
    id: 'cancelly',
    cleanupMs: 500,
    run: (_ctx, _params, signal) =>
      new Promise<SkillRunResult>((resolve) => {
        signal.addEventListener('abort', () => resolve({ ok: false, reason: 'aborted' }), { once: true });
      }),
    cancel: async () => {
      cancelStarted = true;
      await sleep(30);
      cancelEndedAt = Date.now();
    },
  });
  const { scheduler } = makeRig([skill]);
  scheduler.submit(sub('c1', 'cancelly'));
  let terminalAt = 0;
  scheduler.onTaskEnd((result) => {
    if (result.taskId === 'c1') terminalAt = Date.now();
  });
  scheduler.cancel({ taskId: 'c1', reason: 'stop' });
  assert.equal(cancelStarted, true, 'skill.cancel must be invoked immediately');
  await waitFor(() => scheduler.result('c1') !== null);
  assert.ok(cancelEndedAt > 0, 'cancel promise settled');
  assert.ok(terminalAt >= cancelEndedAt, `terminal ${terminalAt} pre-dates cancel end ${cancelEndedAt}`);
  assert.equal(scheduler.result('c1')?.status, 'cancelled');
});

test('scheduler: taskState/results expose /tasks history semantics', async () => {
  const quick = sleepSkill('quick', 20);
  const { scheduler } = makeRig([quick]);
  assert.equal(scheduler.taskState('nope'), 'unknown');
  assert.equal(scheduler.isTaskInFlight('nope'), false);

  scheduler.submit(sub('t1', 'quick'));
  scheduler.submit(sub('t2', 'quick'));
  assert.equal(scheduler.taskState('t1'), 'running');
  assert.equal(scheduler.taskState('t2'), 'queued');
  assert.equal(scheduler.isTaskInFlight('t1'), true);
  assert.equal(scheduler.isTaskInFlight('t2'), true);

  await waitFor(() => scheduler.result('t1') !== null);
  assert.equal(scheduler.taskState('t1'), 'terminal');
  assert.deepEqual(scheduler.results.lookup('t1').state, 'known');
  assert.deepEqual(scheduler.results.lookup('never-seen').state, 'unknown');
  await waitFor(() => scheduler.result('t2') !== null);
  assert.equal(scheduler.taskState('t2'), 'terminal');
});

test('scheduler: onPlanEnd unsubscribe stops future notifications', () => {
  const { scheduler } = makeRig([sleepSkill('quick', 5)]);
  const seen: string[] = [];
  const off = scheduler.onPlanEnd((planId, status) => seen.push(`${planId}:${status}`));
  scheduler.notePlanEnd('p1', 'failed');
  off();
  scheduler.notePlanEnd('p2', 'done');
  assert.deepEqual(seen, ['p1:failed']);
});

test('scheduler: initialSessionId overrides default s-1 and task end logs failure reason', async () => {
  const logs: Array<{ message: string; extra?: Record<string, unknown> }> = [];
  const failing = testSkill({
    id: 'boom',
    run: async () => ({ ok: false, reason: 'all_beds_occupied', effectState: 'known' }),
  });
  const scheduler = new TaskScheduler({
    bot: {} as any,
    hostPlayer: 'Owner',
    observation: () => ({} as any),
    idleCheck: () => true,
    skillLookup: (id) => (id === 'boom' ? failing : undefined),
    initialSessionId: 's-boot-999',
    log: (message, extra) => logs.push({ message, extra }),
  });
  assert.equal(scheduler.sessionId(), 's-boot-999');
  scheduler.submit(sub('b1', 'boom', { sessionId: 's-boot-999' }));
  await waitFor(() => scheduler.result('b1') !== null);
  const endLog = logs.find((l) => l.message === 'task end' && l.extra?.taskId === 'b1');
  assert.equal(endLog?.extra?.reason, 'all_beds_occupied');
});

test('scheduler: automatically wakes sleeping bot before running non-sleep skills', async () => {
  let wokeCount = 0;
  let sleepingDuringSkill: boolean | null = null;
  const fakeBot: any = {
    isSleeping: true,
    async wake() {
      wokeCount += 1;
      fakeBot.isSleeping = false;
    },
  };
  const walk = testSkill({
    id: 'go_to_host',
    run: async (ctx) => {
      sleepingDuringSkill = Boolean((ctx.bot as any).isSleeping);
      return { ok: true, effectState: 'known' };
    },
  });
  const scheduler = new TaskScheduler({
    bot: fakeBot,
    hostPlayer: 'Owner',
    observation: () => ({} as any),
    idleCheck: () => true,
    skillLookup: (id) => (id === 'go_to_host' ? walk : undefined),
  });
  scheduler.submit(sub('w1', 'go_to_host'));
  await waitFor(() => scheduler.result('w1') !== null);
  assert.equal(wokeCount, 1);
  assert.equal(sleepingDuringSkill, false);
  assert.equal(scheduler.result('w1')?.status, 'success');
});
