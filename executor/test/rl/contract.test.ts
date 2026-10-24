import assert from 'node:assert/strict';
import test from 'node:test';
import {
  RL_ACTION_NVEC,
  RL_ACTION_TICKS,
  RL_ACTION_TICK_MODE,
  RL_FEATURE_NAMES,
  RL_OBSERVATION_SIZE,
  RL_PROTOCOL_VERSION,
  validateAction,
  validateClientId,
  validateResetBody,
  validateStepBody,
} from '../../src/rl/contract.js';

test('the RL protocol constants match the spec', () => {
  assert.equal(RL_PROTOCOL_VERSION, 'mc-rl-v1');
  assert.equal(RL_OBSERVATION_SIZE, 32);
  assert.equal(RL_FEATURE_NAMES.length, 32);
  assert.deepEqual([...RL_ACTION_NVEC], [3, 3, 5, 3, 2, 2]);
  assert.equal(RL_ACTION_TICKS, 4);
  assert.equal(RL_ACTION_TICK_MODE, 'hold-minimum-variable-step');
});

test('feature names are in the exact documented order', () => {
  assert.deepEqual(
    [...RL_FEATURE_NAMES],
    [
      'selfHealth',
      'targetHealth',
      'distance',
      'yawError',
      'pitchError',
      'sinYawError',
      'cosYawError',
      'attackCooldown',
      'visible',
      'onGround',
      'velocityForward',
      'velocityRight',
      'velocityY',
      'targetVelocityForward',
      'targetVelocityRight',
      'targetPresent',
      'lastSelfDamage',
      'lastTargetDamage',
      'timeRemaining',
      'edgeForward',
      'edgeBack',
      'edgeLeft',
      'edgeRight',
      'frontBlocked',
      'targetDx',
      'targetDz',
      'targetDy',
      'shieldActive',
      'attackIssued',
      'stagePursuit',
      'inAttackRange',
      'hasWeapon',
    ],
  );
});

test('validateAction accepts six in-range integers', () => {
  const result = validateAction([2, 2, 4, 2, 1, 1]);
  assert.equal(result.ok, true);
  assert.deepEqual(result.ok ? result.value : [], [2, 2, 4, 2, 1, 1]);
});

test('validateAction rejects shape and range violations', () => {
  for (const action of [null, 'x', [], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]]) {
    const result = validateAction(action);
    assert.equal(result.ok, false, `expected ${JSON.stringify(action)} to be rejected`);
  }
  assert.equal(validateAction([3, 0, 0, 0, 0, 0]).ok, false, 'head 0 has 3 values');
  assert.equal(validateAction([0, 0, 5, 0, 0, 0]).ok, false, 'head 2 has 5 values');
  assert.equal(validateAction([0, 0, 0, 0, 2, 0]).ok, false, 'head 4 has 2 values');
  assert.equal(validateAction([0, 0, 0, 0, 0, 2]).ok, false, 'head 5 has 2 values');
  assert.equal(validateAction([-1, 0, 0, 0, 0, 0]).ok, false);
  assert.equal(validateAction([0.5, 0, 0, 0, 0, 0]).ok, false);
  assert.equal(validateAction([0, 0, 0, 0, 0, true]).ok, false);
});

test('validateStepBody accepts a contiguous step request', () => {
  const result = validateStepBody({ episodeId: 'rl-1-42', stepId: 1, action: [0, 0, 0, 0, 0, 0] });
  assert.equal(result.ok, true);
  assert.deepEqual(result.ok ? result.value : null, {
    episodeId: 'rl-1-42',
    stepId: 1,
    action: [0, 0, 0, 0, 0, 0],
  });
});

test('validateStepBody rejects bad identity, step and action', () => {
  assert.equal(validateStepBody(null).ok, false);
  assert.equal(validateStepBody({ stepId: 1, action: [0, 0, 0, 0, 0, 0] }).ok, false);
  assert.equal(validateStepBody({ episodeId: '', stepId: 1, action: [0, 0, 0, 0, 0, 0] }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 0, action: [0, 0, 0, 0, 0, 0] }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 1.5, action: [0, 0, 0, 0, 0, 0] }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 1, action: [9, 0, 0, 0, 0, 0] }).ok, false);
});

test('validateResetBody defaults the stage and validates seed/stage', () => {
  assert.deepEqual(validateResetBody({}), { ok: true, value: { stage: 'stationary' } });
  assert.deepEqual(validateResetBody({ seed: 42, stage: 'pursuit' }), { ok: true, value: { seed: 42, stage: 'pursuit' } });
  assert.equal(validateResetBody({ seed: 1.5 }).ok, false);
  assert.equal(validateResetBody({ seed: -1 }).ok, false);
  assert.equal(validateResetBody({ seed: Number.MAX_SAFE_INTEGER + 1 }).ok, false);
  assert.equal(validateResetBody({ stage: 'patrol' }).ok, false);
  assert.equal(validateResetBody([]).ok, false);
});

test('validateClientId enforces 8..128 [A-Za-z0-9_-]', () => {
  assert.deepEqual(validateClientId('client_AB-123456'), { ok: true, value: 'client_AB-123456' });
  assert.equal(validateClientId('short').ok, false);
  assert.equal(validateClientId('bad client id!').ok, false);
  assert.equal(validateClientId('a'.repeat(129)).ok, false);
  assert.equal(validateClientId(null).ok, false);
});
