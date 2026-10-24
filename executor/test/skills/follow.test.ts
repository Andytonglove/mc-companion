/**
 * follow / go_to_host contract tests (spec 7.1/7.2).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot, type FakeBotHarness } from '../helpers/fakeBot.js';
import { followSkill, goToHostSkill } from '../../src/skills/follow.js';
import { compileParams } from '../../src/skills/params.js';
import { delay, isAbortError, makeContext, runWithTimeout } from './skillCtx.js';

/** Records goal objects set on the fake pathfinder (it only logs names). */
function captureGoals(harness: FakeBotHarness): unknown[] {
  const history: unknown[] = [];
  const pathfinder = harness.bot.pathfinder;
  const original = pathfinder.setGoal.bind(pathfinder);
  pathfinder.setGoal = (goal: unknown): void => {
    if (goal) history.push(goal);
    original(goal);
  };
  return history;
}

function goalName(goal: unknown): string {
  return (goal as { constructor?: { name?: string } })?.constructor?.name ?? 'unknown';
}

test('follow: finite window ends with kind=followed and the goal is cleared', async () => {
  const harness = createFakeBot({ hostPosition: { x: 3, y: 64, z: 0 } });
  const context = makeContext(harness);
  const goals = captureGoals(harness);
  const startedAt = Date.now();
  const result = await runWithTimeout(
    followSkill.run(context.ctx, { distance: 3, durationMs: 1000 }, context.signal),
    6000,
    'follow window',
  );
  const elapsed = Date.now() - startedAt;
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'followed');
  assert.equal(result.data?.durationMs, 1000);
  assert.equal(result.data?.distance, 3);
  assert.ok(elapsed >= 950, `follow finished too early: ${elapsed}ms`);
  assert.ok(elapsed < 5000, `follow overran its window: ${elapsed}ms`);
  const followGoals = goals.filter((goal) => goalName(goal) === 'GoalFollow');
  assert.ok(followGoals.length >= 1, 'a GoalFollow must be set');
  assert.equal((followGoals[0] as { rangeSq: number }).rangeSq, 9);
  assert.equal(harness.calls.setGoal.at(-1), null);
  assert.equal(harness.bot.pathfinder.goal, null);
});

test('follow: configures non-destructive movements', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  const result = await runWithTimeout(
    followSkill.run(context.ctx, { distance: 2, durationMs: 1000 }, context.signal),
    6000,
    'follow movements',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  const movements = harness.bot.pathfinder.movements as {
    canDig: boolean;
    allow1by1towers: boolean;
    scafoldingBlocks: number[];
  };
  assert.ok(movements, 'movements must be installed on the pathfinder');
  assert.equal(movements.canDig, false);
  assert.equal(movements.allow1by1towers, false);
  assert.deepEqual(movements.scafoldingBlocks, []);
});

test('follow: keeps the goal updated when the host moves', async () => {
  const harness = createFakeBot({ hostPosition: { x: 2, y: 64, z: 0 } });
  const context = makeContext(harness);
  const goals = captureGoals(harness);
  const running = followSkill.run(context.ctx, { distance: 3, durationMs: 1000 }, context.signal);
  setTimeout(() => harness.setHost('Owner', { x: 8, y: 64, z: 0 }), 350);
  const result = await runWithTimeout(running, 6000, 'follow moved host');
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  const xPositions = goals
    .filter((goal) => goalName(goal) === 'GoalFollow')
    .map((goal) => (goal as { x: number }).x);
  assert.ok(xPositions.includes(8), `expected a goal on the new host column, saw ${xPositions.join(',')}`);
});

test('follow: missing host fails preconditions and run', async () => {
  const harness = createFakeBot();
  delete harness.bot.players['Owner'];
  const context = makeContext(harness);
  const preconditions = followSkill.preconditions(context.ctx, { distance: 3, durationMs: 1000 });
  assert.equal(preconditions.ok, false);
  assert.match(preconditions.reasons.join(' '), /Owner/);
  const result = await runWithTimeout(
    followSkill.run(context.ctx, { distance: 3, durationMs: 1000 }, context.signal),
    2000,
    'follow missing host',
  );
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /host_unavailable/);
  assert.equal(harness.calls.setGoal.length, 0);
});

test('follow: host disappearing mid-run fails instead of silently succeeding', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  const running = followSkill.run(context.ctx, { distance: 3, durationMs: 5000 }, context.signal);
  setTimeout(() => {
    delete harness.bot.players['Owner'].entity;
  }, 250);
  const result = await runWithTimeout(running, 4000, 'follow lost host');
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /host_lost/);
  assert.notEqual(result.data?.kind, 'followed');
  assert.equal(harness.calls.setGoal.at(-1), null);
});

test('follow: cancel stops pathfinding and never reports completion', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  const running = followSkill.run(context.ctx, { distance: 3, durationMs: 5000 }, context.signal);
  await delay(200);
  assert.equal(goalName(harness.bot.pathfinder.goal), 'GoalFollow');
  followSkill.cancel?.(context.ctx, { distance: 3, durationMs: 5000 }, 'host stop');
  context.controller.abort(new Error('host stop'));
  await assert.rejects(runWithTimeout(running, 4000, 'follow cancel'), (error: unknown) => isAbortError(error));
  assert.equal(harness.calls.setGoal.at(-1), null);
  assert.equal(harness.bot.pathfinder.goal, null);
});

test('follow: a stale ownership token never clears a successor goal', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  let current = 1;
  context.ctx.ownership = {
    current: (): number => current,
    holds: (token: number): boolean => token === current,
  };
  const params = { distance: 3, durationMs: 5000 };
  const running = followSkill.run(context.ctx, params, context.signal);
  await delay(200);
  // A successor took the body before our delayed cleanup ran.
  current = 2;
  followSkill.cancel?.(context.ctx, params, 'handover');
  assert.equal(harness.calls.setGoal.at(-1), 'GoalFollow', 'stale cleanup must not clear the successor goal');
  context.controller.abort(new Error('handover'));
  await assert.rejects(runWithTimeout(running, 4000, 'follow stale token'), (error: unknown) => isAbortError(error));
  assert.equal(harness.calls.setGoal.at(-1), 'GoalFollow');
  assert.equal(goalName(harness.bot.pathfinder.goal), 'GoalFollow');
});

test('follow: params schema applies defaults and rejects bad input', () => {
  const parse = compileParams(followSkill.paramsSchema!);
  const defaults = parse({});
  assert.equal(defaults.ok, true);
  if (defaults.ok) {
    assert.equal(defaults.value.distance, 3);
    assert.equal(defaults.value.durationMs, 600000);
  }
  assert.equal(parse({ distance: 0 }).ok, false);
  assert.equal(parse({ distance: 11 }).ok, false);
  assert.equal(parse({ durationMs: 999 }).ok, false);
  assert.equal(parse({ distance: 3, extra: true }).ok, false);
  assert.equal(followSkill.interruptible, true);
  assert.equal(followSkill.maxRuntimeMs, 3600000);
  assert.equal(followSkill.cleanupMs, 150);
  assert.equal(typeof followSkill.cancel, 'function');
});

test('go_to_host: success requires the real post-goto distance', async () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 }, hostPosition: { x: 2, y: 64, z: 0 } });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    goToHostSkill.run(context.ctx, { range: 2 }, context.signal),
    4000,
    'go_to_host arrival',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'arrived');
  const distance = Number(result.data?.distance);
  assert.ok(Number.isFinite(distance));
  assert.ok(distance <= 2 + 0.6, `distance ${distance} exceeds range tolerance`);
  assert.ok(context.labels.includes('pathfinder.goto'), 'goto must be tracked');
  assert.ok(harness.calls.goto.includes('GoalNear'));
});

test('go_to_host: a resolved goto is not arrival when the host moved', async () => {
  const harness = createFakeBot({ hostPosition: { x: 2, y: 64, z: 0 } });
  harness.script.gotoMs = 40;
  const context = makeContext(harness);
  const running = goToHostSkill.run(context.ctx, { range: 2 }, context.signal);
  setTimeout(() => harness.setHost('Owner', { x: 40, y: 64, z: 0 }), 10);
  const result = await runWithTimeout(running, 4000, 'go_to_host moved host');
  assert.equal(result.ok, false);
  assert.equal(result.data?.kind, 'not_arrived');
  assert.match(result.reason ?? '', /not_arrived/);
  const distance = Number(result.data?.distance);
  assert.ok(distance > 2.6, `distance ${distance} should be outside the arrival tolerance`);
});

test('go_to_host: missing host fails preconditions and run', async () => {
  const harness = createFakeBot();
  delete harness.bot.players['Owner'];
  const context = makeContext(harness);
  const preconditions = goToHostSkill.preconditions(context.ctx, { range: 2 });
  assert.equal(preconditions.ok, false);
  assert.match(preconditions.reasons.join(' '), /Owner/);
  const result = await runWithTimeout(
    goToHostSkill.run(context.ctx, { range: 2 }, context.signal),
    2000,
    'go_to_host missing host',
  );
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /host_unavailable/);
});

test('go_to_host: params schema and definition limits match the spec table', () => {
  const parse = compileParams(goToHostSkill.paramsSchema!);
  const defaults = parse({});
  assert.equal(defaults.ok, true);
  if (defaults.ok) assert.equal(defaults.value.range, 2);
  assert.equal(parse({ range: 0 }).ok, false);
  assert.equal(parse({ range: 9 }).ok, false);
  assert.equal(parse({ range: 2, extra: 1 }).ok, false);
  assert.equal(goToHostSkill.interruptible, true);
  assert.equal(goToHostSkill.maxRuntimeMs, 60000);
  assert.equal(goToHostSkill.cleanupMs, 150);
  assert.equal(typeof goToHostSkill.cancel, 'function');
});
