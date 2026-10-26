import assert from 'node:assert/strict';
import test from 'node:test';
import {
  RL_ACTION_HEADS,
  RL_ACTION_NVEC,
  RL_ACTION_TICKS,
  RL_ACTION_TICK_MODE,
  RL_COMBAT_FEATURE_NAMES,
  RL_COMBAT_OBSERVATION_SIZE,
  RL_DEFAULT_TASK,
  RL_FEATURE_NAMES,
  RL_OBSERVATION_SIZE,
  RL_PROTOCOL_VERSION,
  RL_TASKS,
  RL_TASK_INFO,
  validateAction,
  validateClientId,
  validateResetBody,
  validateStepBody,
} from '../../src/rl/contract.js';
import { buildNavCourse } from '../../src/rl/navigate.js';

test('the RL protocol constants match the v2 contract', () => {
  assert.equal(RL_PROTOCOL_VERSION, 'mc-rl-v2');
  assert.equal(RL_OBSERVATION_SIZE, 48);
  assert.equal(RL_FEATURE_NAMES.length, 48);
  assert.deepEqual([...RL_ACTION_NVEC], [3, 3, 5, 3, 2, 2, 2, 2]);
  assert.deepEqual([...RL_ACTION_HEADS], [
    'forward',
    'strafe',
    'yaw',
    'pitch',
    'attack',
    'shield',
    'jump',
    'sprint',
  ]);
  assert.equal(RL_ACTION_TICKS, 4);
  assert.equal(RL_ACTION_TICK_MODE, 'hold-minimum-variable-step');
  assert.deepEqual([...RL_TASKS], ['duel', 'navigate', 'combat']);
  assert.equal(RL_DEFAULT_TASK, 'duel');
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
      'goalForward',
      'goalRight',
      'goalDy',
      'goalDistance',
      'goalSinYawError',
      'goalCosYawError',
      'gapAhead',
      'headBlocked',
      'wallAhead',
      'solidLeft',
      'solidRight',
      'goalVelocityAlign',
      'taskNavigate',
      'jumpReady',
      'sprintActive',
      'courseProgress',
    ],
  );
});

test('health task metadata covers all tasks with task-specific observation spaces', () => {
  assert.deepEqual(RL_TASK_INFO.map((task) => task.id), ['duel', 'navigate', 'combat']);
  assert.deepEqual([...RL_TASK_INFO[0]!.stages], ['stationary', 'pursuit']);
  assert.deepEqual([...RL_TASK_INFO[1]!.stages], []);
  assert.deepEqual([...RL_TASK_INFO[2]!.stages], []);
  for (const task of RL_TASK_INFO) {
    const combat = task.id === 'combat';
    assert.equal(task.observationSize, combat ? RL_COMBAT_OBSERVATION_SIZE : 48);
    assert.equal(task.featureNames.length, task.observationSize);
    assert.deepEqual(
      [...task.actionNvec],
      combat ? [3, 3, 7, 3, 2, 2, 2, 2, 3] : [3, 3, 5, 3, 2, 2, 2, 2],
    );
    assert.deepEqual(
      [...task.featureNames],
      [...(combat ? RL_COMBAT_FEATURE_NAMES : RL_FEATURE_NAMES)],
    );
  }
});

test('validateResetBody accepts combat with an opponent and rejects misuse', () => {
  const ok = validateResetBody({ task: 'combat', opponent: 'skeleton' });
  assert.equal(ok.ok, true);
  assert.equal(ok.ok ? ok.value.opponent : null, 'skeleton');
  assert.equal(validateResetBody({ task: 'duel', opponent: 'zombie' }).ok, false);
  assert.equal(validateResetBody({ task: 'combat', opponent: 'pig' }).ok, false);
  assert.equal(validateResetBody({ task: 'combat', stage: 'pursuit' }).ok, false);
});

test('validateAction accepts eight in-range integers', () => {
  const result = validateAction([2, 2, 4, 2, 1, 1, 1, 1]);
  assert.equal(result.ok, true);
  assert.deepEqual(result.ok ? result.value : [], [2, 2, 4, 2, 1, 1, 1, 1]);
});

test('validateAction rejects shape and range violations', () => {
  for (const action of [null, 'x', [], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]]) {
    const result = validateAction(action);
    assert.equal(result.ok, false, `expected ${JSON.stringify(action)} to be rejected`);
  }
  assert.equal(validateAction([3, 0, 0, 0, 0, 0, 0, 0]).ok, false, 'head 0 has 3 values');
  assert.equal(validateAction([0, 0, 5, 0, 0, 0, 0, 0]).ok, false, 'head 2 has 5 values');
  assert.equal(validateAction([0, 0, 0, 0, 2, 0, 0, 0]).ok, false, 'head 4 has 2 values');
  assert.equal(validateAction([0, 0, 0, 0, 0, 2, 0, 0]).ok, false, 'head 5 has 2 values');
  assert.equal(validateAction([0, 0, 0, 0, 0, 0, 2, 0]).ok, false, 'head 6 has 2 values');
  assert.equal(validateAction([0, 0, 0, 0, 0, 0, 0, 2]).ok, false, 'head 7 has 2 values');
  assert.equal(validateAction([-1, 0, 0, 0, 0, 0, 0, 0]).ok, false);
  assert.equal(validateAction([0.5, 0, 0, 0, 0, 0, 0, 0]).ok, false);
  assert.equal(validateAction([0, 0, 0, 0, 0, 0, 0, true]).ok, false);
});

test('validateStepBody accepts a contiguous step request', () => {
  const action = [0, 0, 0, 0, 0, 0, 0, 0];
  const result = validateStepBody({ episodeId: 'rl-1-42', stepId: 1, action });
  assert.equal(result.ok, true);
  assert.deepEqual(result.ok ? result.value : null, {
    episodeId: 'rl-1-42',
    stepId: 1,
    action,
  });
});

test('validateStepBody rejects bad identity, step and action', () => {
  const ok = [0, 0, 0, 0, 0, 0, 0, 0];
  assert.equal(validateStepBody(null).ok, false);
  assert.equal(validateStepBody({ stepId: 1, action: ok }).ok, false);
  assert.equal(validateStepBody({ episodeId: '', stepId: 1, action: ok }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 0, action: ok }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 1.5, action: ok }).ok, false);
  assert.equal(validateStepBody({ episodeId: 'rl-1-42', stepId: 1, action: [9, 0, 0, 0, 0, 0, 0, 0] }).ok, false);
});

test('validateResetBody defaults the task/stage and validates task, seed and stage', () => {
  assert.deepEqual(validateResetBody({}), { ok: true, value: { stage: 'stationary', task: 'duel' } });
  assert.deepEqual(validateResetBody({ seed: 42, stage: 'pursuit' }), {
    ok: true,
    value: { seed: 42, stage: 'pursuit', task: 'duel' },
  });
  assert.deepEqual(validateResetBody({ task: 'navigate', seed: 7 }), {
    ok: true,
    value: { seed: 7, stage: 'stationary', task: 'navigate' },
  });
  assert.equal(validateResetBody({ task: 'navigate', stage: 'pursuit' }).ok, false, 'navigate has no stages');
  assert.equal(validateResetBody({ task: 'mining' }).ok, false);
  assert.equal(validateResetBody({ seed: 1.5 }).ok, false);
  assert.equal(validateResetBody({ seed: -1 }).ok, false);
  assert.equal(validateResetBody({ seed: Number.MAX_SAFE_INTEGER + 1 }).ok, false);
  assert.equal(validateResetBody({ stage: 'patrol' }).ok, false);
  assert.equal(validateResetBody([]).ok, false);
});

test('the navigation course is deterministic and stays inside the corridor', () => {
  for (const seed of [0, 1, 42, 424242]) {
    const first = buildNavCourse(seed);
    const second = buildNavCourse(seed);
    assert.deepEqual(first, second);
    assert.equal(first.start.x, -9.5);
    assert.equal(first.goal.x, 9.5);
    assert.ok(Math.abs(first.start.z) <= 2.5);
    for (const door of first.doors) {
      assert.equal(door.z1, door.z0 + 1);
      assert.ok(door.z0 >= -1 && door.z0 <= 0, 'door covers the corridor centre line');
      assert.ok(door.z0 <= 0.5 && 0.5 < door.z1 + 1, 'straight path z=0.5 is inside the doorway');
    }
    assert.ok(first.commands.length > 6);
    assert.ok(first.pillars.length <= 2);
  }
});

test('validateClientId enforces 8..128 [A-Za-z0-9_-]', () => {
  assert.deepEqual(validateClientId('client_AB-123456'), { ok: true, value: 'client_AB-123456' });
  assert.equal(validateClientId('short').ok, false);
  assert.equal(validateClientId('bad client id!').ok, false);
  assert.equal(validateClientId('a'.repeat(129)).ok, false);
  assert.equal(validateClientId(null).ok, false);
});
