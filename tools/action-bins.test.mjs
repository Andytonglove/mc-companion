import assert from 'node:assert/strict';
import test from 'node:test';
import {
  NEUTRAL_PITCH_HEAD,
  NEUTRAL_YAW_HEAD,
  PITCH_OPTIONS_DEG,
  YAW_OPTIONS_DEG,
  pitchDeltaRad,
  pitchHead,
  yawDeltaRad,
  yawHead,
} from './action-bins.mjs';

test('combat yaw bins are centred and symmetric', () => {
  assert.deepEqual(YAW_OPTIONS_DEG, [-15, -5, -1, 0, 1, 5, 15]);
  assert.equal(NEUTRAL_YAW_HEAD, 3);
  assert.equal(yawHead(-0.3), 0);
  assert.equal(yawHead(-0.1), 1);
  assert.equal(yawHead(-0.03), 2);
  assert.equal(yawHead(0), 3);
  assert.equal(yawHead(0.03), 4);
  assert.equal(yawHead(0.1), 5);
  assert.equal(yawHead(0.3), 6);
});

test('combat pitch bins are centred', () => {
  assert.deepEqual(PITCH_OPTIONS_DEG, [-10, 0, 10]);
  assert.equal(NEUTRAL_PITCH_HEAD, 1);
  assert.equal(pitchHead(-0.1), 0);
  assert.equal(pitchHead(0), 1);
  assert.equal(pitchHead(0.1), 2);
});

test('delta lookup uses radians and unknown heads fall back to zero', () => {
  assert.ok(Math.abs(yawDeltaRad(0) - (-15 * Math.PI) / 180) < 1e-12);
  assert.ok(Math.abs(yawDeltaRad(6) - (15 * Math.PI) / 180) < 1e-12);
  assert.equal(yawDeltaRad(3), 0);
  assert.equal(yawDeltaRad(99), 0);
  assert.equal(pitchDeltaRad(1), 0);
});
