import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, type FakeBotHarness } from '../helpers/fakeBot.js';
import { ReflexEngine } from '../../src/reflex/modes.js';
import type { TelemetrySink } from '../../src/core/types.js';
import { FakeScheduler } from './fakes.js';

function setup(harness: FakeBotHarness = createFakeBot({ position: { x: 0, y: 64, z: 0 } })) {
  let clock = 1000;
  const scheduler = new FakeScheduler({ bot: harness.bot, hostPlayer: 'Owner', autoRun: false });
  const marks: Array<{ kind: string; data?: Record<string, unknown> }> = [];
  const telemetry: TelemetrySink = {
    mark: (kind, data) => marks.push({ kind, ...(data ? { data } : {}) }),
  };
  const engine = new ReflexEngine({
    bot: harness.bot,
    scheduler,
    hostPlayer: 'Owner',
    telemetry,
    now: () => clock,
    intervalMs: 60_000,
    log: () => undefined,
  });
  engine.start();
  return {
    harness,
    scheduler,
    engine,
    marks,
    advance(ms: number) {
      clock += ms;
    },
    now: () => clock,
  };
}

const submissionsFor = (scheduler: FakeScheduler, skillId: string) =>
  scheduler.submissions.filter((submission) => submission.skillId === skillId);

test('selfPreservation reacts to lava with a reflex-priority interrupt-all submission', () => {
  const ctx = setup();
  ctx.harness.setBlock('lava', { x: 0, y: 64, z: 0 });
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 1);
  const submission = ctx.scheduler.submissions[0]!;
  assert.equal(submission.skillId, 'reflex_self_preservation');
  assert.equal(submission.priority, 0);
  assert.equal(submission.origin, 'reflex');
  assert.equal(submission.interrupt, 'all');
  assert.equal((submission.params as any).mode, 'lava');
  ctx.engine.stop();
});

test('selfPreservation handles oxygen, readable burning and the hungry eat branch', () => {
  const lowOxygen = setup(createFakeBot({ oxygen: 5, inWater: true }));
  lowOxygen.engine.evaluate();
  assert.equal((lowOxygen.scheduler.submissions[0]!.params as any).mode, 'oxygen');
  lowOxygen.engine.stop();

  // Low/zero oxygen reported while standing on land must not trigger surfacing.
  const dryOxygen = setup(createFakeBot({ oxygen: 0 }));
  dryOxygen.engine.evaluate();
  assert.equal(dryOxygen.scheduler.submissions.length, 0, 'oxygen is only meaningful underwater');
  dryOxygen.engine.stop();

  const burning = setup();
  (burning.harness.bot as any).entity.onFire = true;
  burning.engine.evaluate();
  assert.equal((burning.scheduler.submissions[0]!.params as any).mode, 'flee');
  burning.engine.stop();

  const hungry = setup(createFakeBot({ health: 8, food: 10, inventory: [{ name: 'apple', count: 2 }] }));
  hungry.engine.evaluate();
  assert.equal(hungry.scheduler.submissions.length, 1);
  assert.equal((hungry.scheduler.submissions[0]!.params as any).mode, 'eat');
  hungry.engine.stop();
});

test('hungry-without-food with a threat flees instead of eating', () => {
  const harness = createFakeBot({ health: 20, food: 10 });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 8, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 1);
  assert.equal((ctx.scheduler.submissions[0]!.params as any).mode, 'flee');
  ctx.engine.stop();
});

test('selfDefense triggers on a hostile within 4 and honours its cooldown', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 3, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_self_defense').length, 1);
  const first = ctx.scheduler.submissions[0]!;
  assert.equal(first.interrupt, 'all');
  assert.equal(first.priority, 0);
  assert.equal(first.origin, 'reflex');

  // 1200 ms active window ends at 2200; the 1500 ms cooldown ends at 2500.
  ctx.advance(1300);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_self_defense').length, 1, 'cooldown blocks an immediate repeat');
  ctx.advance(400);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_self_defense').length, 2);
  ctx.engine.stop();
});

test('only a strictly higher-priority reflex takes over; at most one per evaluation', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 }, health: 6, food: 10 });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 3, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 1);
  const first = ctx.scheduler.submissions[0]!;
  // health 6 + threat also satisfies cowardice (3), but selfPreservation (0)
  // wins and its guard stops the evaluation.
  assert.equal(first.skillId, 'reflex_self_preservation');

  // Same evaluation: lava is a selfPreservation condition too; no second start.
  ctx.harness.setBlock('lava', { x: 0, y: 64, z: 0 });
  ctx.advance(100);
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 1, 'the running reflex blocks all lower/equal priorities');
  ctx.engine.stop();
});

test('a higher-priority reflex preempts a running lower-priority reflex', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 3, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions[0]!.skillId, 'reflex_self_defense');
  ctx.advance(100);
  ctx.harness.setBlock('lava', { x: 0, y: 64, z: 0 });
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 2);
  assert.equal(ctx.scheduler.submissions[1]!.skillId, 'reflex_self_preservation');
  ctx.engine.stop();
});

test('guardHost requires a confirmed attacker and runs before unstuck', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 }, hostPosition: { x: 2, y: 64, z: 0 } });
  const attacker = harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 9, y: 64, z: 0 } });
  const ctx = setup(harness);
  // No hurt event yet: guardHost must not guess a nearby mob.
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_guard_host').length, 0);

  const hostEntity = (harness.bot as any).players.Owner.entity;
  ctx.engine.onEvent('entityHurt', { entity: hostEntity, source: attacker });
  ctx.harness.bot.pathfinder.moving = true; // unstuck would also be eligible
  ctx.advance(2900);
  ctx.engine.evaluate();
  const guard = submissionsFor(ctx.scheduler, 'reflex_guard_host');
  assert.equal(guard.length, 1);
  assert.equal((guard[0]!.params as any).targetId, attacker.id);
  assert.equal(guard[0]!.interrupt, 'all');
  ctx.engine.stop();
});

test('guardHost ignores unknown sources but keeps the last confirmed attacker', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 }, hostPosition: { x: 2, y: 64, z: 0 } });
  const attacker = harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 9, y: 64, z: 0 } });
  const ctx = setup(harness);
  const hostEntity = (harness.bot as any).players.Owner.entity;
  ctx.engine.onEvent('entityHurt', { entity: hostEntity, source: null });
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_guard_host').length, 0);

  ctx.engine.onEvent('entityHurt', { entity: hostEntity, source: attacker });
  ctx.engine.onEvent('entityHurt', { entity: hostEntity, source: null });
  ctx.advance(50);
  ctx.engine.evaluate();
  const guard = submissionsFor(ctx.scheduler, 'reflex_guard_host');
  assert.equal(guard.length, 1, 'an unknown source must not clear the 3 s confirmed memory');
  assert.equal((guard[0]!.params as any).targetId, attacker.id);
  ctx.engine.stop();
});

test('guardHost may target another player (documented difference from attack_mob)', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 }, hostPosition: { x: 2, y: 64, z: 0 } });
  const attacker = harness.spawnEntity({
    name: 'Attacker',
    type: 'player',
    username: 'Attacker',
    position: { x: 6, y: 64, z: 0 },
  });
  const ctx = setup(harness);
  const hostEntity = (harness.bot as any).players.Owner.entity;
  ctx.engine.onEvent('entityHurt', { entity: hostEntity, source: attacker });
  ctx.advance(10);
  ctx.engine.evaluate();
  const guard = submissionsFor(ctx.scheduler, 'reflex_guard_host');
  assert.equal(guard.length, 1);
  assert.equal((guard[0]!.params as any).targetId, attacker.id);
  ctx.engine.stop();
});

test('standing still is not stuck; moving without progress is', () => {
  const still = setup();
  still.engine.evaluate();
  still.advance(3100);
  still.engine.evaluate();
  assert.equal(submissionsFor(still.scheduler, 'reflex_unstuck').length, 0);
  still.engine.stop();

  const moving = setup();
  (moving.harness.bot as any).pathfinder.moving = true;
  moving.engine.evaluate();
  moving.advance(3100);
  moving.engine.evaluate();
  const unstuck = submissionsFor(moving.scheduler, 'reflex_unstuck');
  assert.equal(unstuck.length, 1);
  assert.equal(unstuck[0]!.interrupt, 'at-or-below');
  moving.engine.stop();
});

test('at-or-below reflexes do not preempt a Player task by default', () => {
  const harness = createFakeBot();
  const scheduler = new FakeScheduler({ bot: harness.bot, hostPlayer: 'Owner', autoRun: false });
  // Pretend a Player task is running: the fake scheduler reports a current
  // task only while running, so drive it through a real (hanging) submission.
  const hanging = {
    taskId: 'player-task',
    skillId: 'follow',
    params: {},
    priority: 1 as const,
    origin: 'player' as const,
  };
  let clock = 1000;
  const engine = new ReflexEngine({
    bot: harness.bot,
    scheduler,
    hostPlayer: 'Owner',
    now: () => clock,
    intervalMs: 60_000,
  });
  // Without autoRun there is no current task; simulate one by monkey-patching.
  (scheduler as any).state = () => ({
    sessionId: scheduler.sessionId(),
    intentRevision: scheduler.intentRevision(),
    state: 'running',
    faults: [],
    current: { taskId: hanging.taskId, skillId: hanging.skillId, priority: 1, origin: 'player', startedAt: 1 },
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  (harness.bot as any).pathfinder.moving = true;
  engine.start();
  engine.evaluate();
  clock += 3100;
  engine.evaluate();
  assert.equal(submissionsFor(scheduler, 'reflex_unstuck').length, 0, 'Player priority is preserved');
  engine.stop();
});

test('event markers precede evaluation so telemetry latency is never negative', () => {
  const ctx = setup();
  ctx.harness.setBlock('lava', { x: 0, y: 64, z: 0 });
  ctx.engine.onEvent('physicsTick');
  ctx.advance(25);
  ctx.engine.evaluate();
  const start = ctx.marks.find((mark) => mark.kind === 'reflex:start');
  assert.ok(start);
  assert.equal(start!.data?.latencyMs, 25);
  assert.ok((start!.data?.latencyMs as number) >= 0);
  ctx.engine.stop();
});

test('stop() removes the timer and event subscriptions', () => {
  const ctx = setup();
  ctx.engine.stop();
  ctx.harness.setBlock('lava', { x: 0, y: 64, z: 0 });
  ctx.engine.evaluate();
  ctx.harness.emit('entityHurt', (ctx.harness.bot as any).players.Owner.entity, null);
  assert.equal(ctx.scheduler.submissions.length, 0);
});

test('selfDefense recognizes flying hostile mobs such as phantom (type=mob in 1.21.6)', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'phantom', type: 'mob', position: { x: 1, y: 66, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_self_defense').length, 1);
  ctx.engine.stop();
});
