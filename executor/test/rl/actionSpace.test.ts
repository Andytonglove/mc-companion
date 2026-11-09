import assert from 'node:assert/strict';
import test from 'node:test';
import {
  COMBAT_PITCH_OPTIONS_DEG,
  COMBAT_YAW_OPTIONS_DEG,
  DEFAULT_PITCH_OPTIONS_DEG,
  DEFAULT_YAW_OPTIONS_DEG,
  neutralPitchHeadFor,
  neutralYawHeadFor,
  pitchDeltaDegFor,
  yawDeltaDegFor,
} from '../../src/rl/actionSpace.js';

test('combat 9-head look bins are centred on index 3 / 1', () => {
  assert.deepEqual([...COMBAT_YAW_OPTIONS_DEG], [-15, -5, -1, 0, 1, 5, 15]);
  assert.deepEqual([...COMBAT_PITCH_OPTIONS_DEG], [-10, 0, 10]);
  assert.equal(neutralYawHeadFor('combat'), 3);
  assert.equal(neutralPitchHeadFor('combat'), 1);
  assert.equal(COMBAT_YAW_OPTIONS_DEG[neutralYawHeadFor('combat')], 0);
  assert.equal(COMBAT_PITCH_OPTIONS_DEG[neutralPitchHeadFor('combat')], 0);
});

test('combat yaw/pitch deltas map negative, neutral and positive heads', () => {
  assert.equal(yawDeltaDegFor('combat', 0), -15);
  assert.equal(yawDeltaDegFor('combat', 1), -5);
  assert.equal(yawDeltaDegFor('combat', 2), -1);
  assert.equal(yawDeltaDegFor('combat', 3), 0);
  assert.equal(yawDeltaDegFor('combat', 4), 1);
  assert.equal(yawDeltaDegFor('combat', 5), 5);
  assert.equal(yawDeltaDegFor('combat', 6), 15);
  assert.equal(yawDeltaDegFor('combat', undefined), 0);

  assert.equal(pitchDeltaDegFor('combat', 0), -10);
  assert.equal(pitchDeltaDegFor('combat', 1), 0);
  assert.equal(pitchDeltaDegFor('combat', 2), 10);
  assert.equal(pitchDeltaDegFor('combat', undefined), 0);
});

test('legacy duel/navigation look bins keep zero at index 0', () => {
  assert.deepEqual([...DEFAULT_YAW_OPTIONS_DEG], [0, -15, -5, 5, 15]);
  assert.deepEqual([...DEFAULT_PITCH_OPTIONS_DEG], [0, -10, 10]);
  assert.equal(neutralYawHeadFor('duel'), 0);
  assert.equal(neutralPitchHeadFor('duel'), 0);
  assert.equal(yawDeltaDegFor('duel', 0), 0);
  assert.equal(yawDeltaDegFor('duel', undefined), 0);
  assert.equal(pitchDeltaDegFor('navigate', undefined), 0);
});
