import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ACTION_NVEC,
  ALL_BOTS,
  K_ENTITY_SLOTS,
  TEAM_A,
  TEAM_B,
  alliesOf,
  enemiesOf,
  slotsFor,
  targetMaskFor,
  targetNameForSlot,
  teamOf,
  teamReward,
  teamWiped,
} from './nbot-rules.mjs';

test('teams and fixed A1 slot order', () => {
  assert.deepEqual(TEAM_A, ['A1', 'A2']);
  assert.deepEqual(TEAM_B, ['B1', 'B2']);
  assert.equal(teamOf('A1'), 'A');
  assert.equal(teamOf('B2'), 'B');
  assert.deepEqual(enemiesOf('A1'), ['B1', 'B2']);
  assert.deepEqual(alliesOf('A1'), ['A2']);
  assert.equal(K_ENTITY_SLOTS, 4);
  // The learner observation slots are B1, B2, A2, empty.
  assert.deepEqual(slotsFor('A1'), ['B1', 'B2', 'A2']);
  assert.deepEqual(slotsFor('B1'), ['A1', 'A2', 'B2']);
  assert.equal(ALL_BOTS.length, 4);
});

test('8-head target-lock action shape', () => {
  assert.deepEqual(ACTION_NVEC, [5, 3, 3, 2, 2, 2, 2, 3]);
});

test('target head slot -> bot key (0 = no target, out of range = null)', () => {
  assert.equal(targetNameForSlot('A1', 0), null);
  assert.equal(targetNameForSlot('A1', 1), 'B1');
  assert.equal(targetNameForSlot('A1', 2), 'B2');
  assert.equal(targetNameForSlot('A1', 3), 'A2');
  assert.equal(targetNameForSlot('A1', 4), null);
  assert.equal(targetNameForSlot('A1', 9), null);
  assert.equal(targetNameForSlot('A1', '1'), 'B1');
});

test('target mask excludes ally and empty slots; dead enemies are masked', () => {
  const allAlive = Object.fromEntries(ALL_BOTS.map((name) => [name, true]));
  assert.deepEqual(targetMaskFor('A1', allAlive), [1, 1, 1, 0, 0]);

  const b1Dead = { ...allAlive, B1: false };
  assert.deepEqual(targetMaskFor('A1', b1Dead), [1, 0, 1, 0, 0]);
  assert.deepEqual(targetMaskFor('B1', allAlive), [1, 1, 1, 0, 0]);
});

test('team wipe helpers', () => {
  const alive = { A1: true, A2: true, B1: true, B2: true };
  assert.equal(teamWiped(alive, 'B'), false);
  assert.equal(teamWiped({ ...alive, B1: false, B2: false }, 'B'), true);
  assert.equal(teamWiped({ ...alive, A1: false, A2: false }, 'A'), true);
});

test('dense team reward matches the 2-bot target scale', () => {
  assert.equal(teamReward({}), -0.01);
  assert.ok(Math.abs(teamReward({ damageEnemies: 4, damageSelf: 2, damageAlly: 1 }) - (4 - 0.6 * 3 - 0.01)) < 1e-9);
  assert.ok(Math.abs(teamReward({ damageEnemies: 2, won: true }) - (2 - 0.01 + 10)) < 1e-9);
  assert.ok(Math.abs(teamReward({ damageSelf: 1, lost: true }) - (-0.6 - 0.01 - 5)) < 1e-9);
});
