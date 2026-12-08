import { test } from 'node:test';
import assert from 'node:assert/strict';
import { TaskScheduler } from '../../src/core/scheduler.js';
import { PRIORITY, type Observation, type SkillDefinition } from '../../src/core/types.js';

function fakeObservation(): Observation {
  return {
    ts: Date.now(),
    sessionId: 's-1',
    bot: {
      username: 'Companion',
      position: { x: 0, y: 64, z: 0 },
      health: 20,
      food: 20,
      oxygen: 20,
      inWater: false,
      onFire: false,
      dimension: 'overworld',
    },
    inventory: [],
    equipment: { hand: null, 'off-hand': null, head: null, torso: null, legs: null, feet: null },
    entities: [],
    currentTask: null,
    chat: [],
    host: null,
  };
}

function makeHoldSkill(id: string): {
  skill: SkillDefinition;
  release: () => void;
  started: () => boolean;
} {
  let resolveRun: (() => void) | null = null;
  let didStart = false;
  const skill: SkillDefinition = {
    id,
    title: id,
    description: id,
    interruptible: true,
    maxRuntimeMs: 10_000,
    preconditions: () => ({ ok: true, reasons: [] }),
    run: (_ctx, _params, signal) =>
      new Promise((resolve) => {
        didStart = true;
        const finish = () => resolve({ ok: true, effectState: 'known' });
        resolveRun = finish;
        signal.addEventListener('abort', () => finish(), { once: true });
      }),
    cancel: () => {
      resolveRun?.();
    },
  };
  return { skill, release: () => resolveRun?.(), started: () => didStart };
}

test('Proactive (Priority 4) runs when idle and is rejected while busy', async () => {
  const hold = makeHoldSkill('hold');
  const scheduler = new TaskScheduler({
    bot: {} as any,
    hostPlayer: 'Player',
    observation: fakeObservation,
    idleCheck: () => true,
    skillLookup: (id) => (id === 'hold' ? hold.skill : undefined),
  });

  // Cannot raise priority under proactive origin
  const bad = scheduler.submit({
    taskId: 'pro-bad',
    skillId: 'hold',
    params: {},
    priority: PRIORITY.Plan,
    origin: 'proactive',
  });
  assert.equal(bad.accepted, false);

  // Accepted while idle
  const first = scheduler.submit({
    taskId: 'pro-1',
    skillId: 'hold',
    params: {},
    priority: PRIORITY.Proactive,
    origin: 'proactive',
  });
  assert.equal(first.accepted, true);
  assert.equal(scheduler.state().current?.priority, PRIORITY.Proactive);

  // Second proactive task rejected (idle-only, never queued)
  const second = scheduler.submit({
    taskId: 'pro-2',
    skillId: 'hold',
    params: {},
    priority: PRIORITY.Proactive,
    origin: 'proactive',
  });
  assert.equal(second.accepted, false);
  assert.match(second.reasons[0] ?? '', /idle/i);

  hold.release();
  await new Promise((r) => setTimeout(r, 20));
});

test('Plan (P3) and Player (P1) immediately preempt a running Proactive (P4) task', async () => {
  const proSkill = makeHoldSkill('pro_skill');
  const workSkill = makeHoldSkill('work_skill');
  const skills = new Map<string, SkillDefinition>([
    ['pro_skill', proSkill.skill],
    ['work_skill', workSkill.skill],
  ]);
  const scheduler = new TaskScheduler({
    bot: {} as any,
    hostPlayer: 'Player',
    observation: fakeObservation,
    idleCheck: () => true,
    skillLookup: (id) => skills.get(id),
  });

  const ended: Array<{ taskId: string; status: string }> = [];
  scheduler.onTaskEnd((res) => ended.push({ taskId: res.taskId, status: res.status }));

  assert.equal(
    scheduler.submit({
      taskId: 'pro-a',
      skillId: 'pro_skill',
      params: {},
      priority: PRIORITY.Proactive,
      origin: 'proactive',
    }).accepted,
    true,
  );

  // Plan (P3) preempts P4
  assert.equal(
    scheduler.submit({
      taskId: 'plan-a',
      skillId: 'work_skill',
      params: {},
      priority: PRIORITY.Plan,
      origin: 'plan',
    }).accepted,
    true,
  );
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ended.some((e) => e.taskId === 'pro-a' && e.status === 'preempted'), true);
  assert.equal(scheduler.state().current?.taskId, 'plan-a');

  // While P3 is running, P4 is rejected
  assert.equal(
    scheduler.submit({
      taskId: 'pro-b',
      skillId: 'pro_skill',
      params: {},
      priority: PRIORITY.Proactive,
      origin: 'proactive',
    }).accepted,
    false,
  );

  workSkill.release();
  await new Promise((r) => setTimeout(r, 30));
});

test('beginIntent(command) immediately preempts a running Proactive (P4) task', async () => {
  const proSkill = makeHoldSkill('pro_skill');
  const scheduler = new TaskScheduler({
    bot: {} as any,
    hostPlayer: 'Player',
    observation: fakeObservation,
    idleCheck: () => true,
    skillLookup: (id) => (id === 'pro_skill' ? proSkill.skill : undefined),
  });

  const ended: Array<{ taskId: string; status: string; cancelReason?: string }> = [];
  scheduler.onTaskEnd((res) =>
    ended.push({ taskId: res.taskId, status: res.status, cancelReason: res.cancelReason }),
  );

  assert.equal(
    scheduler.submit({
      taskId: 'pro-cmd',
      skillId: 'pro_skill',
      params: {},
      priority: PRIORITY.Proactive,
      origin: 'proactive',
    }).accepted,
    true,
  );

  scheduler.beginIntent('host-chat', 'command');
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ended.length, 1);
  assert.equal(ended[0]?.taskId, 'pro-cmd');
  assert.equal(ended[0]?.status, 'preempted');
  assert.equal(ended[0]?.cancelReason, 'host-command');
});
