import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, type FakeBotHarness } from '../helpers/fakeBot.js';
import { ReflexEngine, assessCombatEngagement } from '../../src/reflex/modes.js';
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

test('selfDefense engages ranged skeleton up to 16 blocks and retaliates when bot is hurt', () => {
  // 1. Skeleton at 14 blocks triggers selfDefense immediately instead of getting shot for free
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  const skel = harness.spawnEntity({ name: 'skeleton', type: 'mob', position: { x: 14, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  const defs = submissionsFor(ctx.scheduler, 'reflex_self_defense');
  assert.equal(defs.length, 1);
  assert.equal((defs[0]!.params as any).targetId, skel.id);
  ctx.engine.stop();

  // 2. Self hurt by unknown source (arrow) retaliates against nearest hostile within 16 blocks
  const h2 = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  const zom = h2.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 11, y: 64, z: 0 } });
  const ctx2 = setup(h2);
  ctx2.engine.onEvent('entityHurt', { entity: h2.bot.entity, source: null });
  ctx2.engine.evaluate();
  const defs2 = submissionsFor(ctx2.scheduler, 'reflex_self_defense');
  assert.equal(defs2.length, 1);
  assert.equal((defs2[0]!.params as any).targetId, zom.id);
  ctx2.engine.stop();
});

test('selfPreservation never chooses eat when food >= 19 (avoids Food is full loop)', () => {
  const harness = createFakeBot({
    health: 6,
    food: 19,
    inventory: [{ name: 'rotten_flesh', count: 4 }],
  });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 10, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(ctx.scheduler.submissions.length, 1);
  assert.equal((ctx.scheduler.submissions[0]!.params as any).mode, 'flee');
  ctx.engine.stop();
});

test('selfPreservation does not flee at full HP when food=16 without food, and surfaces only when oxygen <= 10 in water', () => {
  // 1. Full health (20), food 16, no food, zombie at 10m -> must NOT trigger blind flee
  const fullHp = createFakeBot({ health: 20, food: 16 });
  fullHp.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 10, y: 64, z: 0 } });
  const ctx1 = setup(fullHp);
  ctx1.engine.evaluate();
  assert.equal(submissionsFor(ctx1.scheduler, 'reflex_self_preservation').length, 0);
  ctx1.engine.stop();

  // 2. Head submerged at full oxygen (20) must NOT interrupt normal swimming/pickup
  const submergedFullO2 = createFakeBot({ position: { x: 0, y: 60, z: 0 }, oxygen: 20, inWater: false });
  submergedFullO2.setBlock('water', { x: 0, y: 60, z: 0 });
  submergedFullO2.setBlock('water', { x: 0, y: 61, z: 0 });
  const ctx2 = setup(submergedFullO2);
  ctx2.engine.evaluate();
  assert.equal(submissionsFor(ctx2.scheduler, 'reflex_self_preservation').length, 0);
  ctx2.engine.stop();

  // 3. In water with oxygen=13 (> 10) must NOT trigger emergency surfacing
  const midO2 = createFakeBot({ position: { x: 0, y: 60, z: 0 }, oxygen: 13, inWater: true });
  const ctx3 = setup(midO2);
  ctx3.engine.evaluate();
  assert.equal(submissionsFor(ctx3.scheduler, 'reflex_self_preservation').length, 0);
  ctx3.engine.stop();

  // 4. Head submerged with oxygen <= 10 triggers oxygen surfacing even when entity.isInWater is false
  const submergedLowO2 = createFakeBot({ position: { x: 0, y: 60, z: 0 }, oxygen: 10, inWater: false });
  submergedLowO2.setBlock('water', { x: 0, y: 60, z: 0 });
  submergedLowO2.setBlock('water', { x: 0, y: 61, z: 0 });
  const ctx4 = setup(submergedLowO2);
  ctx4.engine.evaluate();
  assert.equal(submissionsFor(ctx4.scheduler, 'reflex_self_preservation').length, 1);
  assert.equal((ctx4.scheduler.submissions[0]!.params as any).mode, 'oxygen');
  ctx4.engine.stop();

  // 5. In water with oxygen <= 10 triggers oxygen surfacing
  const lowO2 = createFakeBot({ position: { x: 0, y: 60, z: 0 }, oxygen: 9, inWater: true });
  const ctx5 = setup(lowO2);
  ctx5.engine.evaluate();
  assert.equal(submissionsFor(ctx5.scheduler, 'reflex_self_preservation').length, 1);
  assert.equal((ctx5.scheduler.submissions[0]!.params as any).mode, 'oxygen');
  ctx5.engine.stop();
});

test('reflex engine does not pile duplicate equal-priority reflexes into scheduler queue while running', () => {
  const harness = createFakeBot({ health: 6, food: 10 });
  harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 5, y: 64, z: 0 } });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_self_preservation').length, 1);
  const firstId = ctx.scheduler.submissions[0]!.taskId;

  // Simulate the first selfPreservation still running in the scheduler past active.until
  (ctx.scheduler as any).state = () => ({
    sessionId: ctx.scheduler.sessionId(),
    intentRevision: ctx.scheduler.intentRevision(),
    state: 'running',
    faults: [],
    current: { taskId: firstId, skillId: 'reflex_self_preservation', priority: 0, origin: 'reflex', startedAt: 1000 },
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  ctx.advance(3000);
  ctx.engine.evaluate();
  ctx.advance(3000);
  ctx.engine.evaluate();
  assert.equal(
    submissionsFor(ctx.scheduler, 'reflex_self_preservation').length,
    1,
    'must not pile duplicate selfPreservation tasks while one is already running',
  );
  ctx.engine.stop();
});

test('combat engagement ignores hostiles behind walls, on other floors, or with unreachable/long detour paths', () => {
  // 1. Zombie behind a solid stone wall -> ignored
  const walled = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  walled.setBlock('stone', { x: 2, y: 64, z: 0 });
  walled.setBlock('stone', { x: 2, y: 65, z: 0 });
  const walledZombie = walled.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 4, y: 64, z: 0 } });
  const wallRes = assessCombatEngagement(walled.bot, walledZombie);
  assert.equal(wallRes.engage, false);
  assert.equal(wallRes.reason, 'wall_blocked');
  const ctxWall = setup(walled);
  ctxWall.engine.evaluate();
  assert.equal(submissionsFor(ctxWall.scheduler, 'reflex_self_defense').length, 0);
  ctxWall.engine.stop();

  // 2. Zombie 4 blocks upstairs -> ignored
  const upstairs = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  const upZombie = upstairs.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 3, y: 68, z: 0 } });
  const upRes = assessCombatEngagement(upstairs.bot, upZombie);
  assert.equal(upRes.engage, false);
  assert.equal(upRes.reason, 'vertical_gap');

  // 3. Skeleton behind solid wall -> ignored; open-field skeleton -> engaged
  const skelWall = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  skelWall.setBlock('cobblestone', { x: 4, y: 64, z: 0 });
  skelWall.setBlock('cobblestone', { x: 4, y: 65, z: 0 });
  const blockedSkel = skelWall.spawnEntity({ name: 'skeleton', type: 'mob', position: { x: 10, y: 64, z: 0 } });
  assert.equal(assessCombatEngagement(skelWall.bot, blockedSkel).engage, false);

  const openSkelBot = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  const openSkel = openSkelBot.spawnEntity({ name: 'skeleton', type: 'mob', position: { x: 12, y: 64, z: 0 } });
  assert.equal(assessCombatEngagement(openSkelBot.bot, openSkel).engage, true);

  // 4. Unreachable or excessive-detour path -> ignored
  const detourBot = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  (detourBot.bot as any).pathfinder.movements = {};
  (detourBot.bot as any).pathfinder.getPathTo = () => ({ status: 'noPath', path: [] });
  const unreachable = detourBot.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 5, y: 64, z: 0 } });
  const noPathRes = assessCombatEngagement(detourBot.bot, unreachable);
  assert.equal(noPathRes.engage, false);
  assert.equal(noPathRes.reason, 'no_path');

  (detourBot.bot as any).pathfinder.getPathTo = () => ({ status: 'success', path: new Array(25).fill({}) });
  const farDetourRes = assessCombatEngagement(detourBot.bot, unreachable, { nowMs: Date.now() + 5000 });
  assert.equal(farDetourRes.engage, false);
  assert.equal(farDetourRes.reason, 'path_too_far');
});

test('unstuck does not falsely trigger right after transitioning from stationary to moving', () => {
  const ctx = setup();
  // Stand still for 3.5s
  ctx.engine.evaluate();
  ctx.advance(3500);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_unstuck').length, 0);

  // Start moving and evaluate 100ms later -> must NOT fire unstuck prematurely
  (ctx.harness.bot as any).pathfinder.moving = true;
  ctx.advance(100);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_unstuck').length, 0);

  // Continuously stuck moving for >3s -> now unstuck fires
  ctx.advance(3100);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_unstuck').length, 1);
  ctx.engine.stop();
});

test('reflex_regroup does not preempt active go_to_host or follow tasks even when host is >24 blocks away', () => {
  const harness = createFakeBot({ position: { x: 0, y: 40, z: 0 }, hostPosition: { x: 35, y: 64, z: 0 } });
  const ctx = setup(harness);

  // Simulate proactive go_to_host running (priority 4)
  (ctx.scheduler as any).state = () => ({
    sessionId: ctx.scheduler.sessionId(),
    intentRevision: ctx.scheduler.intentRevision(),
    state: 'running',
    faults: [],
    current: { taskId: 'pro-go-1', skillId: 'go_to_host', priority: 4, origin: 'proactive', startedAt: 1000 },
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_regroup').length, 0, 'go_to_host must not be preempted');

  // Simulate idle follow running (priority 4)
  (ctx.scheduler as any).state = () => ({
    sessionId: ctx.scheduler.sessionId(),
    intentRevision: ctx.scheduler.intentRevision(),
    state: 'running',
    faults: [],
    current: { taskId: 'pro-follow-1', skillId: 'follow', priority: 4, origin: 'proactive', startedAt: 1000 },
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_regroup').length, 0, 'follow must not be preempted');

  // When idle, regroup still triggers cleanly
  (ctx.scheduler as any).state = () => ({
    sessionId: ctx.scheduler.sessionId(),
    intentRevision: ctx.scheduler.intentRevision(),
    state: 'idle',
    faults: [],
    current: null,
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_regroup').length, 1);
  ctx.engine.stop();
});

test('reflex_regroup does not trigger while bot is in water (prevents oxygen<->regroup ping-pong)', () => {
  const harness = createFakeBot({
    position: { x: 0, y: 62, z: 0 },
    hostPosition: { x: 35, y: 64, z: 0 },
    inWater: true,
    oxygen: 20,
  });
  harness.setBlock('water', { x: 0, y: 62, z: 0 });
  const ctx = setup(harness);
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_regroup').length, 0, 'regroup must yield while in water');
  ctx.engine.stop();
});

test('fleeAwayFrom holds sneak instead of sprinting off a cliff when surrounded by drops', async () => {
  const harness = createFakeBot({ position: { x: 0.5, y: 80, z: 0.5 }, health: 5 });
  // Single 1x1 pillar top surrounded by void/cliff on all sides
  harness.setBlock('stone', { x: 0, y: 79, z: 0 });
  const threat = harness.spawnEntity({ name: 'pillager', type: 'mob', position: { x: 0.5, y: 80, z: -3 } });
  const controls: Record<string, boolean> = {};
  let sawSneak = false;
  let sawForward = false;
  (harness.bot as any).setControlState = (k: string, v: boolean) => {
    controls[k] = v;
    if (k === 'sneak' && v) sawSneak = true;
    if (k === 'forward' && v) sawForward = true;
  };
  const { REFLEX_SKILLS_BY_ID, REFLEX_SKILL_IDS } = await import('../../src/reflex/modes.js');
  const cowardice = REFLEX_SKILLS_BY_ID.get(REFLEX_SKILL_IDS.cowardice)!;
  const res = await cowardice.run(
    {
      bot: harness.bot,
      hostPlayer: 'Owner',
      shared: new Map(),
      observation: () => ({}) as any,
      log: () => {},
    },
    { targetId: threat.id, durationMs: 150 },
    new AbortController().signal,
  );
  assert.equal(res.ok, true);
  assert.equal(sawForward, false, 'must never sprint forward off a surrounded cliff top');
  assert.equal(sawSneak, true, 'must hold sneak on cliff edge');
  assert.equal(controls.sneak, false, 'sneak must be released in finally');
});

test('reflex_regroup does not preempt an active travel task (e.g. walking home to fetch an axe)', () => {
  const harness = createFakeBot({
    position: { x: 0, y: 64, z: 0 },
    hostPosition: { x: 35, y: 64, z: 0 },
  });
  const ctx = setup(harness);
  (ctx.scheduler as any).state = () => ({
    sessionId: ctx.scheduler.sessionId(),
    intentRevision: ctx.scheduler.intentRevision(),
    state: 'running',
    faults: [],
    current: {
      taskId: 'pro-req-travel-1',
      skillId: 'travel',
      priority: 4,
      origin: 'proactive',
      startedAt: 1,
    },
    queueDepth: 0,
    bodyOperations: 0,
    metrics: {},
  });
  ctx.engine.evaluate();
  assert.equal(submissionsFor(ctx.scheduler, 'reflex_regroup').length, 0, 'travel must not be yanked back by regroup');
  ctx.engine.stop();
});
