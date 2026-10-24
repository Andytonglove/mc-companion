import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import type { FakeBotHarness } from '../helpers/fakeBot.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import { PlanExecutor, PlanLedger, canonicalFingerprint } from '../../src/core/plans.js';
import type {
  Observation,
  PlanRecord,
  SkillContext,
  SkillDefinition,
  SkillRunResult,
} from '../../src/core/types.js';

const observation = (() => ({}) as unknown as Observation);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(predicate: () => boolean, timeoutMs = 3000, label = 'condition'): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${label}`);
    await sleep(2);
  }
}

function testSkill(
  overrides: Partial<SkillDefinition<Record<string, unknown>>> & { id: string },
): SkillDefinition<any> {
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

function sleepSkill(id: string, ms: number): SkillDefinition<any> {
  return testSkill({
    id,
    run: async () => {
      await sleep(ms);
      return { ok: true };
    },
  });
}

function abortableSkill(id: string, ms = 5000): SkillDefinition<any> {
  return testSkill({
    id,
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

function makePlanRig(
  skills: SkillDefinition<any>[],
  opts: {
    claimLookup?: (commandId: number) => { ok: boolean; kind?: string };
    cleanupMs?: number;
    ledger?: PlanLedger;
  } = {},
): { fake: FakeBotHarness; scheduler: TaskScheduler; ledger: PlanLedger; plans: PlanExecutor } {
  const fake = createFakeBot();
  const byId = new Map<string, SkillDefinition<any>>(skills.map((skill) => [skill.id, skill]));
  const scheduler = new TaskScheduler({
    bot: fake.bot,
    hostPlayer: 'Owner',
    observation,
    cleanupMs: opts.cleanupMs ?? 300,
    skillLookup: (id: string) => byId.get(id),
    log: () => {},
  });
  const ledger = opts.ledger ?? new PlanLedger();
  const plans = new PlanExecutor({
    scheduler,
    ledger,
    log: () => {},
    ...(opts.claimLookup ? { claimLookup: opts.claimLookup } : {}),
  });
  return { fake, scheduler, ledger, plans };
}

function step(
  taskId: string,
  skillId = 'inventory',
  params: Record<string, unknown> = {},
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return { taskId, skillId, params, ...extra };
}

function planBody(scheduler: TaskScheduler, overrides: Record<string, unknown> = {}): Record<string, any> {
  return {
    schemaVersion: '1',
    sessionId: scheduler.sessionId(),
    intentRevision: scheduler.intentRevision(),
    requestId: 'req-1',
    planId: 'plan-1',
    steps: [step('t1')],
    ...overrides,
  };
}

test('plans: a four-step plan is accepted atomically and run to done', async () => {
  const runs: string[] = [];
  const inventory = testSkill({
    id: 'inventory',
    run: async (_ctx, params) => {
      runs.push(String(params.label ?? 'step'));
      return { ok: true };
    },
  });
  const { scheduler, plans } = makePlanRig([inventory]);
  const body = planBody(scheduler, {
    steps: [
      step('s0', 'inventory', { label: 'a' }),
      step('s1', 'inventory', { label: 'b' }),
      step('s2', 'inventory', { label: 'c' }),
      step('s3', 'inventory', { label: 'd' }),
    ],
  });
  const outcome = plans.accept(body);
  assert.equal(outcome.ok, true);
  if (!outcome.ok) return;
  assert.equal(outcome.duplicate, false);
  assert.equal(outcome.plan.status, 'accepted');
  assert.equal(outcome.plan.priority, 3);
  assert.equal(outcome.plan.steps.length, 4);
  assert.deepEqual(outcome.plan.steps.map((s) => s.status), ['pending', 'pending', 'pending', 'pending']);

  await waitFor(() => plans.get('plan-1')?.status === 'done', 3000, 'plan done');
  const plan = plans.get('plan-1');
  assert.ok(plan);
  assert.deepEqual(plan.steps.map((s) => s.status), ['success', 'success', 'success', 'success']);
  assert.equal(runs.length, 4);
  assert.ok(plan.revision > 1, 'revision advances with status changes');
  assert.equal(scheduler.state().current, null);

  const planEnd = scheduler.eventsAfter(0).events.find((event) => event.kind === 'plan_end');
  assert.equal(planEnd?.planId, 'plan-1');
  assert.equal(planEnd?.planStatus, 'done');
});

test('plans: five steps are rejected atomically with no execution and no reservations', async () => {
  let runs = 0;
  const inventory = testSkill({ id: 'inventory', run: async () => { runs += 1; return { ok: true }; } });
  const { scheduler, plans } = makePlanRig([inventory]);
  const body = planBody(scheduler, {
    steps: [step('s0'), step('s1'), step('s2'), step('s3'), step('s4')],
  });
  const outcome = plans.accept(body);
  assert.equal(outcome.ok, false);
  if (!outcome.ok) {
    assert.equal(outcome.code, 'invalid');
    assert.match(outcome.reasons.join('; '), /at most four steps/);
  }
  assert.equal(plans.get('plan-1'), null);
  await sleep(30);
  assert.equal(runs, 0);
  assert.deepEqual(scheduler.reserveTaskIds(['s0', 's1', 's2', 's3', 's4']), { ok: true, conflicts: [] });
});

test('plans: an exact replay returns duplicate without re-execution (key order is irrelevant)', async () => {
  let runs = 0;
  const inventory = testSkill({ id: 'inventory', run: async () => { runs += 1; return { ok: true }; } });
  const { scheduler, plans } = makePlanRig([inventory]);
  const body = planBody(scheduler);
  const first = plans.accept(body);
  assert.equal(first.ok, true);
  await waitFor(() => plans.get('plan-1')?.status === 'done');
  assert.equal(runs, 1);

  const replay = plans.accept(structuredClone(body));
  assert.equal(replay.ok, true);
  if (replay.ok) {
    assert.equal(replay.duplicate, true);
    assert.equal(replay.plan.planId, 'plan-1');
  }
  // Same content, different key insertion order: still the same fingerprint.
  const reordered = {
    steps: body.steps,
    planId: body.planId,
    requestId: body.requestId,
    intentRevision: body.intentRevision,
    sessionId: body.sessionId,
    schemaVersion: body.schemaVersion,
  };
  const reorderReplay = plans.accept(reordered);
  assert.equal(reorderReplay.ok, true);
  if (reorderReplay.ok) assert.equal(reorderReplay.duplicate, true);

  await sleep(30);
  assert.equal(runs, 1, 'no step may execute twice');
});

test('plans: same planId with different content conflicts, and requestIds are unique', async () => {
  const inventory = sleepSkill('inventory', 2);
  const { scheduler, plans } = makePlanRig([inventory]);
  const body = planBody(scheduler);
  assert.equal(plans.accept(body).ok, true);
  await waitFor(() => plans.get('plan-1')?.status === 'done');

  const changed = structuredClone(body);
  changed.steps = [step('t1', 'inventory', { different: true })];
  const conflict = plans.accept(changed);
  assert.equal(conflict.ok, false);
  if (!conflict.ok) {
    assert.equal(conflict.code, 'conflict');
    assert.match(conflict.reasons.join('; '), /different content/);
  }

  const otherPlanSameRequest = planBody(scheduler, {
    planId: 'plan-2',
    steps: [step('u1')],
  });
  const requestConflict = plans.accept(otherPlanSameRequest);
  assert.equal(requestConflict.ok, false);
  if (!requestConflict.ok) {
    assert.equal(requestConflict.code, 'conflict');
    assert.match(requestConflict.reasons.join('; '), /requestId/);
  }
});

test('plans: expired, stale-session and stale-intent requests are rejected', async () => {
  const inventory = sleepSkill('inventory', 2);
  const { scheduler, plans } = makePlanRig([inventory]);

  const expired = plans.accept(planBody(scheduler, { expiresAt: Date.now() - 1 }));
  assert.equal(expired.ok, false);
  if (!expired.ok) {
    assert.equal(expired.code, 'stale');
    assert.match(expired.reasons.join('; '), /expired/);
  }

  const staleSession = plans.accept(
    planBody(scheduler, { sessionId: 's-old', planId: 'plan-2', requestId: 'req-2', steps: [step('t2')] }),
  );
  assert.equal(staleSession.ok, false);
  if (!staleSession.ok) {
    assert.equal(staleSession.code, 'stale');
    assert.match(staleSession.reasons.join('; '), /stale session/);
  }

  const staleIntent = plans.accept(
    planBody(scheduler, {
      intentRevision: scheduler.intentRevision() + 5,
      planId: 'plan-3',
      requestId: 'req-3',
      steps: [step('t3')],
    }),
  );
  assert.equal(staleIntent.ok, false);
  if (!staleIntent.ok) {
    assert.equal(staleIntent.code, 'stale');
    assert.match(staleIntent.reasons.join('; '), /stale intent revision/);
  }
});

test('plans: non-last follow requires an explicit integer durationMs', async () => {
  const follow = testSkill({ id: 'follow', run: async () => ({ ok: true }) });
  const inventory = sleepSkill('inventory', 2);
  const { scheduler, plans } = makePlanRig([follow, inventory]);

  const missing = plans.accept(
    planBody(scheduler, {
      steps: [step('f0', 'follow', { distance: 3 }), step('t1', 'inventory')],
    }),
  );
  assert.equal(missing.ok, false);
  if (!missing.ok) {
    assert.equal(missing.code, 'invalid');
    assert.match(missing.reasons.join('; '), /durationMs/);
  }

  const withDuration = plans.accept(
    planBody(scheduler, {
      planId: 'plan-ok',
      requestId: 'req-ok',
      steps: [step('f1', 'follow', { distance: 3, durationMs: 5000 }), step('t2', 'inventory')],
    }),
  );
  assert.equal(withDuration.ok, true);
  await waitFor(() => plans.get('plan-ok')?.status === 'done');
});

test('plans: reserved task ids cannot be reused by a plan', async () => {
  let runs = 0;
  const inventory = testSkill({ id: 'inventory', run: async () => { runs += 1; return { ok: true }; } });
  const { scheduler, plans } = makePlanRig([inventory]);
  assert.deepEqual(scheduler.reserveTaskIds(['t1']), { ok: true, conflicts: [] });
  const outcome = plans.accept(planBody(scheduler));
  assert.equal(outcome.ok, false);
  if (!outcome.ok) {
    assert.equal(outcome.code, 'conflict');
    assert.match(outcome.reasons.join('; '), /already reserved/);
  }
  await sleep(20);
  assert.equal(runs, 0);
});

test('plans: a failed step fails the plan and cancels the remaining steps', async () => {
  const order: string[] = [];
  const okSkill = testSkill({ id: 'ok', run: async () => { order.push('ok'); return { ok: true }; } });
  const badSkill = testSkill({ id: 'bad', run: async () => { order.push('bad'); return { ok: false, reason: 'boom' }; } });
  const neverSkill = testSkill({ id: 'never', run: async () => { order.push('never'); return { ok: true }; } });
  const { scheduler, plans } = makePlanRig([okSkill, badSkill, neverSkill]);

  const outcome = plans.accept(
    planBody(scheduler, {
      steps: [step('s0', 'ok'), step('s1', 'bad'), step('s2', 'never')],
    }),
  );
  assert.equal(outcome.ok, true);
  await waitFor(() => plans.get('plan-1')?.status === 'failed');
  const plan = plans.get('plan-1');
  assert.ok(plan);
  assert.deepEqual(plan.steps.map((s) => s.status), ['success', 'failed', 'cancelled']);
  assert.equal(plan.steps[1]?.result?.reason, 'boom');
  const cancelled = plan.steps[2];
  assert.equal(cancelled?.result?.status, 'cancelled');
  assert.equal(cancelled?.result?.effectState, 'known');
  assert.equal(cancelled?.result?.durationMs, 0);
  assert.match(cancelled?.result?.reason ?? '', /plan aborted/);
  assert.deepEqual(order, ['ok', 'bad']);

  const planEnd = scheduler.eventsAfter(0).events.find((event) => event.kind === 'plan_end');
  assert.equal(planEnd?.planStatus, 'failed');
});

test('plans: per-step preconditions run at execution time (step 1 may create what step 2 needs)', async () => {
  const shared: SkillContext[] = [];
  const make = testSkill({
    id: 'make',
    run: async (ctx) => {
      shared.push(ctx);
      ctx.shared.set('tool', true);
      return { ok: true };
    },
  });
  const use = testSkill({
    id: 'use',
    preconditions: (ctx) =>
      ctx.shared.get('tool') === true ? { ok: true, reasons: [] } : { ok: false, reasons: ['missing tool'] },
    run: async () => ({ ok: true }),
  });
  const { scheduler, plans } = makePlanRig([make, use]);
  const outcome = plans.accept(planBody(scheduler, { steps: [step('m1', 'make'), step('u1', 'use')] }));
  assert.equal(outcome.ok, true, 'accept must not demand future world preconditions');
  await waitFor(() => plans.get('plan-1')?.status === 'done');
  assert.deepEqual(plans.get('plan-1')?.steps.map((s) => s.status), ['success', 'success']);
});

test('plans: command-bound plans require a claimed control command', async () => {
  const hold = abortableSkill('hold', 5000);

  const chatRig = makePlanRig([hold], { claimLookup: () => ({ ok: true, kind: 'chat' }) });
  const chatBound = chatRig.plans.accept(planBody(chatRig.scheduler, { commandId: 7, steps: [step('h', 'hold')] }));
  assert.equal(chatBound.ok, false);
  if (!chatBound.ok) {
    assert.equal(chatBound.code, 'invalid');
    assert.match(chatBound.reasons.join('; '), /cannot authorise/);
  }

  const unclaimedRig = makePlanRig([hold], { claimLookup: () => ({ ok: false }) });
  const unclaimed = unclaimedRig.plans.accept(
    planBody(unclaimedRig.scheduler, { commandId: 7, steps: [step('h', 'hold')] }),
  );
  assert.equal(unclaimed.ok, false);
  if (!unclaimed.ok) assert.match(unclaimed.reasons.join('; '), /not claimed/);

  const noLookupRig = makePlanRig([hold]);
  const noLookup = noLookupRig.plans.accept(planBody(noLookupRig.scheduler, { commandId: 7, steps: [step('h', 'hold')] }));
  assert.equal(noLookup.ok, false);
  if (!noLookup.ok) assert.match(noLookup.reasons.join('; '), /cannot be verified/);

  const controlRig = makePlanRig([hold], { claimLookup: () => ({ ok: true, kind: 'control' }) });
  const control = controlRig.plans.accept(planBody(controlRig.scheduler, { commandId: 7, steps: [step('h', 'hold')] }));
  assert.equal(control.ok, true);
  if (control.ok) assert.equal(control.plan.priority, 1);
  await waitFor(() => controlRig.scheduler.state().current?.taskId === 'h');
  assert.equal(controlRig.scheduler.state().current?.priority, 1, 'command-bound plans run at Player priority');
  assert.equal(controlRig.plans.cancel('plan-1', 'test cleanup').ok, true);
  await waitFor(() => controlRig.plans.get('plan-1')?.status === 'cancelled');
});

test('plans: cancel() cancels the running step and the remaining steps', async () => {
  const hold = abortableSkill('hold', 5000);
  const quick = sleepSkill('quick', 5);
  const { scheduler, plans } = makePlanRig([hold, quick]);
  assert.equal(
    plans.accept(planBody(scheduler, { steps: [step('h1', 'hold'), step('q1', 'quick'), step('q2', 'quick')] })).ok,
    true,
  );
  await waitFor(() => scheduler.state().current?.taskId === 'h1');

  const outcome = plans.cancel('plan-1', 'user asked to stop');
  assert.equal(outcome.ok, true);
  const record = plans.get('plan-1');
  assert.ok(record);
  assert.equal(record.status, 'cancelled');
  assert.equal(record.steps[1]?.status, 'cancelled');
  assert.equal(record.steps[2]?.status, 'cancelled');
  const cancelledStep = record.steps[1];
  assert.equal(cancelledStep?.result?.status, 'cancelled');
  assert.equal(cancelledStep?.result?.effectState, 'known');
  assert.equal(cancelledStep?.result?.durationMs, 0);

  await waitFor(() => plans.get('plan-1')?.steps[0]?.status === 'cancelled');
  assert.equal(plans.get('plan-1')?.status, 'cancelled', 'a cancelled plan is not overwritten by the step result');
  const planEnd = scheduler.eventsAfter(0).events.find((event) => event.kind === 'plan_end');
  assert.equal(planEnd?.planStatus, 'cancelled');

  assert.equal(plans.cancel('plan-unknown', 'x').ok, false);
  assert.equal(plans.cancel('plan-1', 'again').ok, true, 'cancel is idempotent');
});

test('plans: structural validation reports every problem and never reserves ids', async () => {
  const inventory = sleepSkill('inventory', 2);
  const { scheduler, plans } = makePlanRig([inventory]);
  const base = planBody(scheduler);
  const cases: Array<{ body: Record<string, unknown>; pattern: RegExp }> = [
    { body: { ...base, planId: 'p-dup', steps: [step('d1'), step('d1')] }, pattern: /duplicate taskId/ },
    { body: { ...base, planId: 'p-timeout', steps: [step('t1', 'inventory', {}, { timeoutMs: 0 })] }, pattern: /timeoutMs/ },
    {
      body: { ...base, planId: 'p-reason', steps: [step('t1', 'inventory', {}, { reason: 'x'.repeat(201) })] },
      pattern: /reason/,
    },
    { body: { ...base, planId: 'p-recovery-a', recoveryAttempt: 1 }, pattern: /together/ },
    {
      body: { ...base, planId: 'p-recovery-b', rootFailureId: 'root', recoveryAttempt: 2 },
      pattern: /exactly 1/,
    },
    { body: { ...base, planId: 'p-version', schemaVersion: 1 }, pattern: /schemaVersion/ },
    { body: { ...base, planId: 'p-extra', priority: 1 }, pattern: /unexpected field: priority/ },
    { body: { ...base, planId: 'p-params', steps: [step('t1', 'inventory', [] as never)] }, pattern: /params/ },
    { body: { ...base, planId: 'p-empty', steps: [] }, pattern: /1\.\.4/ },
  ];
  for (const testCase of cases) {
    const outcome = plans.accept(testCase.body);
    assert.equal(outcome.ok, false, `expected rejection for ${testCase.pattern}`);
    if (!outcome.ok) {
      assert.equal(outcome.code, 'invalid');
      assert.match(outcome.reasons.join('; '), testCase.pattern);
    }
  }
  // None of the rejected plans reserved their task ids.
  assert.deepEqual(scheduler.reserveTaskIds(['d1', 't1']), { ok: true, conflicts: [] });

  const unknownSkill = plans.accept(planBody(scheduler, { planId: 'p-unknown', steps: [step('u1', 'teleport')] }));
  assert.equal(unknownSkill.ok, false);
  if (!unknownSkill.ok) assert.match(unknownSkill.reasons.join('; '), /unknown skill/);
});

test('plans: params defaults are bound on a copy and originalParams is kept', async () => {
  const collect = testSkill({
    id: 'collect_blocks',
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        block: { type: 'string' },
        count: { type: 'integer', minimum: 1, maximum: 256, default: 1 },
      },
      required: ['block'],
    },
    run: async () => ({ ok: true }),
  });
  const { scheduler, plans } = makePlanRig([collect]);
  const rawParams = { block: 'oak_log' };
  const body = planBody(scheduler, { steps: [step('c1', 'collect_blocks', rawParams)] });
  const outcome = plans.accept(body);
  assert.equal(outcome.ok, true);
  if (!outcome.ok) return;
  const record = outcome.plan;
  assert.deepEqual(record.steps[0]?.params, { block: 'oak_log', count: 1 });
  assert.deepEqual(record.steps[0]?.originalParams, { block: 'oak_log' });
  assert.deepEqual(rawParams, { block: 'oak_log' }, 'caller params must not be mutated');
  await waitFor(() => plans.get('plan-1')?.status === 'done');

  const invalid = plans.accept(
    planBody(scheduler, {
      planId: 'plan-bad',
      requestId: 'req-bad',
      steps: [step('c2', 'collect_blocks', { block: 'oak_log', count: 'many' })],
    }),
  );
  assert.equal(invalid.ok, false);
  if (!invalid.ok) assert.match(invalid.reasons.join('; '), /count/);
});

test('plans: a step timeout becomes a failed plan and cancels the rest', async () => {
  const slow = testSkill({
    id: 'slow',
    run: async () => {
      await sleep(60);
      return { ok: true };
    },
  });
  const quick = sleepSkill('quick', 5);
  const { scheduler, plans } = makePlanRig([slow, quick], { cleanupMs: 300 });
  const outcome = plans.accept(
    planBody(scheduler, {
      steps: [step('s1', 'slow', {}, { timeoutMs: 10 }), step('s2', 'quick')],
    }),
  );
  assert.equal(outcome.ok, true);
  await waitFor(() => plans.get('plan-1')?.status === 'failed', 3000, 'plan failed on timeout');
  const plan = plans.get('plan-1');
  assert.equal(plan?.steps[0]?.status, 'timeout');
  assert.equal(plan?.steps[0]?.result?.effectState, 'known');
  assert.equal(plan?.steps[1]?.status, 'cancelled');
});

test('plans: plan ledger capacity rejects new plans', async () => {
  const inventory = sleepSkill('inventory', 2);
  const ledger = new PlanLedger({ capacity: 1 });
  const { scheduler, plans } = makePlanRig([inventory], { ledger });
  assert.equal(plans.accept(planBody(scheduler)).ok, true);
  await waitFor(() => plans.get('plan-1')?.status === 'done');
  const second = plans.accept(
    planBody(scheduler, { planId: 'plan-2', requestId: 'req-2', steps: [step('t2')] }),
  );
  assert.equal(second.ok, false);
  if (!second.ok) {
    assert.equal(second.code, 'capacity');
    assert.match(second.reasons.join('; '), /full/);
  }
});

test('plans: canonicalFingerprint sorts keys recursively but preserves array order', () => {
  assert.equal(canonicalFingerprint({ b: 1, a: 2 }), canonicalFingerprint({ a: 2, b: 1 }));
  assert.notEqual(canonicalFingerprint([1, 2]), canonicalFingerprint([2, 1]));
  assert.equal(canonicalFingerprint({ a: undefined, b: 1 }), canonicalFingerprint({ b: 1 }));
  assert.equal(canonicalFingerprint({ n: Number.NaN }), canonicalFingerprint({ n: null }));
  assert.equal(
    canonicalFingerprint({ deep: { z: [{ b: 1, a: 2 }], y: null } }),
    canonicalFingerprint({ deep: { y: null, z: [{ a: 2, b: 1 }] } }),
  );
  const circular: Record<string, unknown> = {};
  circular.self = circular;
  assert.throws(() => canonicalFingerprint(circular), TypeError);
});

test('plans: get() exposes the authoritative record and unknown ids are null', () => {
  const { plans } = makePlanRig([sleepSkill('inventory', 2)]);
  assert.equal(plans.get('nope'), null);
});
