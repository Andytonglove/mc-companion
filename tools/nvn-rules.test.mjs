import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ACTION_NVEC,
  DEFAULT_SIZES,
  LEARNER_ID,
  MAX_ENTITIES,
  MAX_TEAM_SIZE,
  TARGET_NVEC,
  attributeDamage,
  entityFocusStats,
  isMobId,
  mobAggroOnViewer,
  mobIdsOf,
  normalizeRoster,
  playerIdsOf,
  resolveGear,
  rosterBots,
  scriptedCooldownTicks,
  slotForName,
  slotsFor,
  spawnSpots,
  targetMaskFor,
  targetNameForSlot,
  teamOf,
  teamReward,
  cooperationReward,
  teamWiped,
} from './nvn-rules.mjs';

const rosterOf = (a, b) => normalizeRoster({ sizes: { A: a, B: b } });

test('fixed max-7 token / target-head contract', () => {
  assert.equal(MAX_ENTITIES, 7);
  assert.equal(MAX_TEAM_SIZE, 4);
  assert.equal(TARGET_NVEC, 8);
  assert.deepEqual(ACTION_NVEC, [8, 3, 3, 2, 2, 2, 2, 3]);
  assert.deepEqual(DEFAULT_SIZES, { A: 2, B: 2 });
});

test('1v1 .. 4v4 rosters: A1 learner, everything else scripted', () => {
  for (let a = 1; a <= 4; a += 1) {
    for (let b = 1; b <= 4; b += 1) {
      const roster = rosterOf(a, b);
      assert.deepEqual(roster.sizes, { A: a, B: b });
      assert.equal(roster.learner, LEARNER_ID);
      assert.equal(roster.A[0], 'A1');
      assert.equal(roster.A.length, a);
      assert.equal(roster.B.length, b);
      assert.equal(rosterBots(roster).length, a + b);
      assert.equal(roster.controllers.A1, 'learner');
      for (const id of rosterBots(roster).filter((name) => name !== 'A1')) {
        assert.equal(roster.controllers[id], 'scripted');
      }
      // Every roster bot except A1 itself sees all other bots in fixed slots.
      for (const id of rosterBots(roster)) {
        assert.equal(slotsFor(roster, id).length, Math.min(a + b - 1, MAX_ENTITIES));
      }
    }
  }
});

test('explicit teams config, frozen controller accepted', () => {
  const roster = normalizeRoster({
    teams: {
      A: ['A1', { id: 'A2' }],
      B: [{ id: 'B1', controller: 'frozen' }, 'B2', 'B3'],
    },
  });
  assert.deepEqual(roster.A, ['A1', 'A2']);
  assert.deepEqual(roster.B, ['B1', 'B2', 'B3']);
  assert.equal(roster.controllers.A1, 'learner');
  assert.equal(roster.controllers.A2, 'scripted');
  assert.equal(roster.controllers.B1, 'frozen');
  assert.equal(roster.controllers.B3, 'scripted');
});

test('invalid rosters are rejected with a clear error', () => {
  assert.throws(() => rosterOf(0, 2), /team A size/);
  assert.throws(() => rosterOf(2, 5), /team B size/);
  assert.throws(() => rosterOf(2.5, 2), /team A size/);
  assert.throws(() => normalizeRoster({ teams: { A: ['A2'], B: ['B1'] } }), /must start with the learner/);
  assert.throws(() => normalizeRoster({ teams: { A: ['A1'], B: ['B1', 'B1'] } }), /duplicate bot id/);
  assert.throws(() => normalizeRoster({ teams: { A: ['A1'], B: ['A2'] } }), /invalid B-team bot id/);
  assert.throws(
    () => normalizeRoster({ teams: { A: ['A1'], B: [{ id: 'B1', controller: 'nope' }] } }),
    /unknown controller/,
  );
  assert.equal(
    normalizeRoster({ teams: { A: ['A1'], B: [{ id: 'B1', controller: 'learner' }] } }).controllers.B1,
    'learner',
  );
});

test('slots are enemies first, then allies, then padding', () => {
  assert.deepEqual(slotsFor(rosterOf(1, 1), 'A1'), ['B1']);
  assert.deepEqual(slotsFor(rosterOf(1, 2), 'A1'), ['B1', 'B2']);
  assert.deepEqual(slotsFor(rosterOf(2, 2), 'A1'), ['B1', 'B2', 'A2']);
  assert.deepEqual(slotsFor(rosterOf(2, 3), 'A1'), ['B1', 'B2', 'B3', 'A2']);
  assert.deepEqual(slotsFor(rosterOf(3, 3), 'A1'), ['B1', 'B2', 'B3', 'A2', 'A3']);
  assert.deepEqual(slotsFor(rosterOf(4, 4), 'A1'), ['B1', 'B2', 'B3', 'B4', 'A2', 'A3', 'A4']);
  // The mirrored view for a scripted opponent.
  assert.deepEqual(slotsFor(rosterOf(2, 3), 'B1'), ['A1', 'A2', 'B2', 'B3']);
  assert.equal(slotForName(rosterOf(2, 3), 'A1', 'B3'), 3);
  assert.equal(slotForName(rosterOf(2, 3), 'A1', 'A2'), 4);
  assert.equal(slotForName(rosterOf(2, 3), 'A1', 'A3'), 0);
});

test('slot -> bot id (0 = no target, padding/out of range = null)', () => {
  const roster = rosterOf(2, 3);
  assert.equal(targetNameForSlot(roster, 'A1', 0), null);
  assert.equal(targetNameForSlot(roster, 'A1', 1), 'B1');
  assert.equal(targetNameForSlot(roster, 'A1', 3), 'B3');
  assert.equal(targetNameForSlot(roster, 'A1', 4), 'A2');
  assert.equal(targetNameForSlot(roster, 'A1', 5), null);
  assert.equal(targetNameForSlot(roster, 'A1', 8), null);
  assert.equal(targetNameForSlot(roster, 'A1', '2'), 'B2');
});

test('target mask: 8 wide, excludes allies, padding and dead bots', () => {
  const allAlive = (roster) => Object.fromEntries(rosterBots(roster).map((name) => [name, true]));

  assert.deepEqual(targetMaskFor(rosterOf(1, 1), 'A1', allAlive(rosterOf(1, 1))), [1, 1, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(targetMaskFor(rosterOf(1, 2), 'A1', allAlive(rosterOf(1, 2))), [1, 1, 1, 0, 0, 0, 0, 0]);
  assert.deepEqual(targetMaskFor(rosterOf(2, 2), 'A1', allAlive(rosterOf(2, 2))), [1, 1, 1, 0, 0, 0, 0, 0]);
  assert.deepEqual(targetMaskFor(rosterOf(2, 3), 'A1', allAlive(rosterOf(2, 3))), [1, 1, 1, 1, 0, 0, 0, 0]);
  assert.deepEqual(targetMaskFor(rosterOf(3, 3), 'A1', allAlive(rosterOf(3, 3))), [1, 1, 1, 1, 0, 0, 0, 0]);
  assert.deepEqual(targetMaskFor(rosterOf(4, 4), 'A1', allAlive(rosterOf(4, 4))), [1, 1, 1, 1, 1, 0, 0, 0]);

  // B1 sees the A team first; its own allies are masked.
  assert.deepEqual(targetMaskFor(rosterOf(2, 3), 'B1', allAlive(rosterOf(2, 3))), [1, 1, 1, 0, 0, 0, 0, 0]);

  const roster = rosterOf(2, 3);
  const alive = { ...allAlive(roster), B2: false };
  assert.deepEqual(targetMaskFor(roster, 'A1', alive), [1, 1, 0, 1, 0, 0, 0, 0]);
  // Dead allies stay masked; ids missing from the alive map count as dead.
  assert.deepEqual(targetMaskFor(roster, 'A1', { B1: true, B3: true, A2: false }), [1, 1, 0, 1, 0, 0, 0, 0]);
});

test('slot identity does not shift when a bot dies', () => {
  const roster = rosterOf(2, 3);
  const before = slotsFor(roster, 'A1');
  const alive = Object.fromEntries(rosterBots(roster).map((name) => [name, true]));
  targetMaskFor(roster, 'A1', { ...alive, B2: false });
  assert.deepEqual(slotsFor(roster, 'A1'), before);
});

test('team wipe helpers cover 1v1 and 2v3', () => {
  const solo = rosterOf(1, 1);
  assert.equal(teamWiped(solo, { A1: true, B1: false }, 'A'), false);
  assert.equal(teamWiped(solo, { A1: true, B1: false }, 'B'), true);

  const roster = rosterOf(2, 3);
  const alive = Object.fromEntries(rosterBots(roster).map((name) => [name, true]));
  assert.equal(teamWiped(roster, { ...alive, B1: false }, 'B'), false);
  assert.equal(teamWiped(roster, { ...alive, B1: false, B2: false, B3: false }, 'B'), true);
  assert.equal(teamWiped(roster, { ...alive, A1: false }, 'A'), false);
  assert.equal(teamWiped(roster, { ...alive, A1: false, A2: false }, 'A'), true);
});

test('dense team reward matches the target-bridge scale', () => {
  assert.equal(teamReward({}), -0.01);
  assert.ok(Math.abs(teamReward({ damageEnemies: 4, damageSelf: 2, damageAlly: 1 }) - (4 - 0.6 * 3 - 0.01)) < 1e-9);
  assert.ok(Math.abs(teamReward({ damageEnemies: 2, won: true }) - (2 - 0.01 + 10)) < 1e-9);
  assert.ok(Math.abs(teamReward({ damageSelf: 1, lost: true }) - (-0.6 - 0.01 - 5)) < 1e-9);
});

test('spawn spots split the teams on x and spread evenly on z', () => {
  const two = spawnSpots(rosterOf(2, 2), { distance: 3.5, arenaX: 1000 });
  assert.deepEqual(two.A1, { team: 'A', x: 996.5, z: -0.75 });
  assert.deepEqual(two.A2, { team: 'A', x: 996.5, z: 0.75 });
  assert.deepEqual(two.B1, { team: 'B', x: 1003.5, z: -0.75 });
  assert.deepEqual(two.B2, { team: 'B', x: 1003.5, z: 0.75 });

  const three = spawnSpots(rosterOf(1, 3), { distance: 3, arenaX: 0 });
  assert.deepEqual(three.B1, { team: 'B', x: 3, z: -1.5 });
  assert.deepEqual(three.B2, { team: 'B', x: 3, z: 0 });
  assert.deepEqual(three.B3, { team: 'B', x: 3, z: 1.5 });
  assert.deepEqual(three.A1, { team: 'A', x: -3, z: 0 });
  assert.equal(teamOf(rosterOf(1, 3), 'B3'), 'B');
});

test('reset controllers override can script the learner', () => {
  const roster = normalizeRoster({ sizes: { A: 2, B: 2 }, controllers: { A1: 'scripted' } });
  assert.equal(roster.controllers.A1, 'scripted');
  assert.equal(roster.controllers.A2, 'scripted');
});


test('cooperation reward: focus fire, peel, rescue', () => {
  const focus = cooperationReward({
    lastTarget: { A1: 'B1', A2: 'B1' }, damage: { B1: 4 }, before: { A1: 20, A2: 20 }, after: { A1: 20, A2: 20 },
  });
  assert.ok(focus >= 0.4);
  const peel = cooperationReward({
    lastTarget: { A1: 'B1', A2: 'B2', B1: 'A2' }, damage: { B1: 3 }, before: { A1: 20, A2: 6 }, after: { A1: 20, A2: 5 },
  });
  assert.ok(peel >= 0.3);
  const rescue = cooperationReward({
    lastTarget: { A1: 'B1', A2: 'B2' }, damage: {}, before: { A1: 5, A2: 20 }, after: { A1: 4, A2: 20 },
  });
  assert.equal(rescue, 0); // no damage this step
});

test('entityFocusStats is symmetric across A1, A2, B1, and B2 viewers', () => {
  const roster = rosterOf(2, 2);
  // A1 targets B1, A2 targets B1 (focus fire on B1); B1 targets A2, B2 targets A1.
  const lastTarget = { A1: 'B1', A2: 'B1', B1: 'A2', B2: 'A1' };

  // From A1's view: B1 is focused by ally A2, NOT targeting A1; B2 IS targeting A1.
  assert.deepEqual(entityFocusStats({ roster, viewer: 'A1', target: 'B1', lastTarget, attackCooldown: 0.5 }), {
    focusGroup: 1, aggroOnLearner: 0, attackCooldown: 0.5,
  });
  assert.deepEqual(entityFocusStats({ roster, viewer: 'A1', target: 'B2', lastTarget, attackCooldown: 1 }), {
    focusGroup: 0, aggroOnLearner: 1, attackCooldown: 1,
  });

  // From A2's view: B1 IS targeting A2 (previously broke because A1 was hardcoded!).
  assert.deepEqual(entityFocusStats({ roster, viewer: 'A2', target: 'B1', lastTarget, attackCooldown: 1 }), {
    focusGroup: 1, aggroOnLearner: 1, attackCooldown: 1,
  });

  // From B1's view: A1 is targeted by B2 (allyFocus=1) and targeting B1 (aggro=1);
  // B2 is B1's ally so aggroOnLearner must be 0.
  assert.deepEqual(entityFocusStats({ roster, viewer: 'B1', target: 'A1', lastTarget, attackCooldown: 0.25 }), {
    focusGroup: 1, aggroOnLearner: 1, attackCooldown: 0.25,
  });
  assert.deepEqual(entityFocusStats({ roster, viewer: 'B1', target: 'B2', lastTarget, attackCooldown: 1 }), {
    focusGroup: 1, aggroOnLearner: 0, attackCooldown: 1,
  });
});

test('attributeDamage splits direct hits, falls back cleanly, and never leaks across teams', () => {
  const roster = rosterOf(2, 2);
  // Direct single-attacker hits on both teams.
  const direct = attributeDamage({
    roster,
    drops: { B1: 6, A2: 4 },
    attackIssued: { A1: true, A2: false, B1: true, B2: false },
    attackTarget: { A1: 'B1', B1: 'A2' },
  });
  assert.deepEqual(direct, { A1: 6, A2: 0, B1: 4, B2: 0 });

  // Simultaneous focus fire by A1 and A2 on B1 splits damage evenly.
  const split = attributeDamage({
    roster,
    drops: { B1: 8 },
    attackIssued: { A1: true, A2: true, B1: false, B2: false },
    attackTarget: { A1: 'B1', A2: 'B1' },
  });
  assert.deepEqual(split, { A1: 4, A2: 4, B1: 0, B2: 0 });

  // No attacker issued a swing -> no fake credit.
  const none = attributeDamage({
    roster,
    drops: { B1: 5 },
    attackIssued: { A1: false, A2: false, B1: false, B2: false },
    attackTarget: {},
  });
  assert.deepEqual(none, { A1: 0, A2: 0, B1: 0, B2: 0 });
});

test('resolveGear supports symmetric aGear/bGear with backward-compatible defaults', () => {
  const roster = rosterOf(2, 2);
  assert.equal(resolveGear(roster, 'A1', {}), 'default');
  assert.equal(resolveGear(roster, 'B1', { bGear: 'leather' }), 'leather');
  assert.equal(resolveGear(roster, 'A1', { bGear: 'leather' }), 'default');
  assert.equal(resolveGear(roster, 'A2', { aGear: 'iron', bGear: 'iron' }), 'iron');
  assert.equal(resolveGear(roster, 'B2', { aGear: 'iron', bGear: 'diamond' }), 'diamond');
});

test('scriptedCooldownTicks uses deterministic virtual ticks independent of wall clock', () => {
  assert.equal(scriptedCooldownTicks('standard'), 20);
  assert.equal(scriptedCooldownTicks('focus'), 20);
  assert.equal(scriptedCooldownTicks('aggressive'), 14);
  assert.equal(scriptedCooldownTicks('standard', 24), 24);
  assert.equal(scriptedCooldownTicks('standard', 5), 13); // never faster than legal 13-tick cooldown
});

test('unified player+mob rosters via bMobs and explicit teams.B', () => {
  // 2v2 pure mobs via bMobs shorthand
  const pureMobs = normalizeRoster({ sizes: { A: 2, B: 0 }, bMobs: ['zombie', 'skeleton'] });
  assert.deepEqual(pureMobs.A, ['A1', 'A2']);
  assert.deepEqual(pureMobs.B, ['B1', 'B2']);
  assert.deepEqual(pureMobs.kinds, { A1: 'player', A2: 'player', B1: 'zombie', B2: 'skeleton' });
  assert.equal(pureMobs.controllers.B1, 'mob');
  assert.equal(pureMobs.controllers.B2, 'mob');
  assert.deepEqual(mobIdsOf(pureMobs), ['B1', 'B2']);
  assert.deepEqual(playerIdsOf(pureMobs), ['A1', 'A2']);
  assert.equal(isMobId(pureMobs, 'B1'), true);
  assert.equal(isMobId(pureMobs, 'A1'), false);

  // 2v3 mixed 1 player + 2 mobs via bMobs
  const mixed = normalizeRoster({
    sizes: { A: 2, B: 1 },
    bMobs: ['zombie', 'creeper'],
    controllers: { A1: 'learner', A2: 'learner', B1: 'scripted' },
  });
  assert.deepEqual(mixed.B, ['B1', 'B2', 'B3']);
  assert.deepEqual(mixed.kinds, { A1: 'player', A2: 'player', B1: 'player', B2: 'zombie', B3: 'creeper' });
  assert.equal(mixed.controllers.A2, 'learner');
  assert.equal(mixed.controllers.B1, 'scripted');
  assert.equal(mixed.controllers.B2, 'mob');
  assert.deepEqual(slotsFor(mixed, 'A1'), ['B1', 'B2', 'B3', 'A2']);
  assert.deepEqual(
    targetMaskFor(mixed, 'A1', { A1: true, A2: true, B1: true, B2: false, B3: true }),
    [1, 1, 0, 1, 0, 0, 0, 0],
  );

  // Explicit teams.B mixed player + mob
  const explicit = normalizeRoster({
    teams: {
      A: [{ id: 'A1', controller: 'learner' }, { id: 'A2', controller: 'learner' }],
      B: [{ id: 'B1', controller: 'scripted' }, { id: 'B2', kind: 'minecraft:spider' }],
    },
  });
  assert.equal(explicit.kinds.B2, 'spider');
  assert.equal(explicit.controllers.B2, 'mob');

  // Invalid mixed rosters rejected cleanly
  assert.throws(() => normalizeRoster({ sizes: { A: 2, B: 2 }, bMobs: ['dragon'] }), /unsupported entity kind/);
  assert.throws(() => normalizeRoster({ sizes: { A: 2, B: 3 }, bMobs: ['zombie', 'skeleton'] }), /total size/);
  assert.throws(
    () => normalizeRoster({ teams: { A: [{ id: 'A1', kind: 'zombie' }], B: ['B1'] } }),
    /team A only supports player/,
  );
  assert.throws(
    () => normalizeRoster({ teams: { A: ['A1'], B: [{ id: 'B1', kind: 'zombie', controller: 'scripted' }] } }),
    /must use controller "mob"/,
  );
});

test('3v3 and 4v4 rosters allow all A1..A4 and B1..B4 players as learners', () => {
  const r4 = normalizeRoster({
    sizes: { A: 4, B: 4 },
    controllers: {
      A1: 'learner', A2: 'learner', A3: 'learner', A4: 'learner',
      B1: 'learner', B2: 'learner', B3: 'learner', B4: 'learner',
    },
  });
  for (const id of [...r4.A, ...r4.B]) {
    assert.equal(r4.controllers[id], 'learner');
  }
  assert.deepEqual(slotsFor(r4, 'A3'), ['B1', 'B2', 'B3', 'B4', 'A1', 'A2', 'A4']);
});

test('mobAggroOnViewer distinguishes faced/chased target from flanking ally', () => {
  // Mob at (0,0) facing -x (yaw = +pi/2 -> fwd = (-1, 0)) moving toward tank at (-3, 0),
  // while DPS flanks behind mob at (+3, 0).
  const mobPos = { x: 0, z: 0 };
  const mobYaw = Math.PI / 2;
  const mobVel = { x: -0.2, z: 0 };
  const tankPos = { x: -3, z: 0 };
  const dpsPos = { x: 3, z: 0 };

  assert.equal(mobAggroOnViewer({ mobPos, mobYaw, mobVel, viewerPos: tankPos, allyPositions: [dpsPos] }), 1);
  assert.equal(mobAggroOnViewer({ mobPos, mobYaw, mobVel, viewerPos: dpsPos, allyPositions: [tankPos] }), 0);
  // Solo player always gets aggro=1.
  assert.equal(mobAggroOnViewer({ mobPos, mobYaw, mobVel, viewerPos: dpsPos, allyPositions: [] }), 1);
});
