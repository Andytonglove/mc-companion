import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot } from '../helpers/fakeBot.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import { PlanExecutor, PlanLedger } from '../../src/core/plans.js';
import { TaskResumeController } from '../../src/core/taskResume.js';
import { PRIORITY, type SkillDefinition, type TaskResult } from '../../src/core/types.js';

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await wait(15);
  }
  throw new Error('waitFor timed out');
}

test('TaskResumeController automatically resumes standing follow after P0 reflex finishes', async () => {
  const { bot } = createFakeBot();
  const started: Array<{ taskId: string; skillId: string; params: Record<string, unknown> }> = [];
  let releaseReflex!: () => void;

  const followSkill: SkillDefinition<any> = {
    id: 'follow',
    title: 'follow',
    description: 'follow host',
    interruptible: true,
    maxRuntimeMs: 60_000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run(_ctx, params, signal) {
      started.push({ taskId: `run-${started.length}`, skillId: 'follow', params });
      await new Promise<void>((resolve) => {
        if (signal.aborted) resolve();
        else signal.addEventListener('abort', () => resolve(), { once: true });
      });
      return { ok: true };
    },
  };

  const reflexSkill: SkillDefinition<any> = {
    id: 'reflex_self_defense',
    title: 'self defense',
    description: 'combat',
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run() {
      await new Promise<void>((resolve) => {
        releaseReflex = resolve;
      });
      return { ok: true };
    },
  };

  const skills = new Map<string, SkillDefinition<any>>([
    ['follow', followSkill],
    ['reflex_self_defense', reflexSkill],
  ]);
  const scheduler = new TaskScheduler({
    bot,
    hostPlayer: 'Owner',
    observation: () => ({} as any),
    idleCheck: () => true,
    skillLookup: (id) => skills.get(id),
  });
  const resume = new TaskResumeController({
    scheduler,
    resumeDelayMs: 25,
    isAreaSafe: () => true,
  });
  resume.start();

  const rev = scheduler.beginIntent('host-follow', 'command');
  const sid = scheduler.sessionId();
  const followSubmit = scheduler.submit({
    taskId: 'chat-follow-1',
    skillId: 'follow',
    params: { distance: 3 },
    priority: PRIORITY.Player,
    origin: 'player',
    sessionId: sid,
    intentRevision: rev,
  });
  assert.equal(followSubmit.accepted, true);
  resume.notePlayerTask({
    taskId: 'chat-follow-1',
    skillId: 'follow',
    params: { distance: 3 },
    sessionId: sid,
    intentRevision: rev,
  });
  await waitFor(() => started.length === 1);

  // P0 reflex preempts follow.
  const reflexSubmit = scheduler.submit({
    taskId: 'reflex-selfDefense-1',
    skillId: 'reflex_self_defense',
    params: {},
    priority: PRIORITY.Reflex,
    origin: 'reflex',
    interrupt: 'all',
  });
  assert.equal(reflexSubmit.accepted, true);
  await waitFor(() => typeof releaseReflex === 'function');

  // Reflex finishes -> follow should automatically resume.
  releaseReflex();
  await waitFor(() => started.length === 2);
  assert.deepEqual(started[1]!.params, { distance: 3 });

  // Host stop clears standing follow and does not resume again.
  resume.clear('host-stop');
  scheduler.beginIntent('host-stop', 'stop');
  scheduler.cancel({ reason: 'host-stop' });
  await wait(80);
  assert.equal(started.length, 2);
  resume.stop();
});

test('TaskResumeController resumes interrupted collect_blocks with remaining count', async () => {
  const { bot } = createFakeBot();
  const collectRuns: number[] = [];
  let releaseReflex!: () => void;

  const collectSkill: SkillDefinition<any> = {
    id: 'collect_blocks',
    title: 'collect',
    description: 'collect blocks',
    interruptible: true,
    maxRuntimeMs: 60_000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run(_ctx, params, signal) {
      collectRuns.push(params.count);
      if (collectRuns.length === 1) {
        await new Promise<void>((resolve) => {
          signal.addEventListener('abort', () => resolve(), { once: true });
        });
        return { ok: false, reason: 'aborted', metrics: { collected: 4 }, data: { block: 'oak_log', collected: 4 } };
      }
      return { ok: true, metrics: { collected: params.count }, data: { block: 'oak_log', collected: params.count } };
    },
  };

  const reflexSkill: SkillDefinition<any> = {
    id: 'reflex_self_defense',
    title: 'self defense',
    description: 'combat',
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run() {
      await new Promise<void>((resolve) => {
        releaseReflex = resolve;
      });
      return { ok: true };
    },
  };

  const skills = new Map<string, SkillDefinition<any>>([
    ['collect_blocks', collectSkill],
    ['reflex_self_defense', reflexSkill],
  ]);
  const scheduler = new TaskScheduler({
    bot,
    hostPlayer: 'Owner',
    observation: () => ({} as any),
    idleCheck: () => true,
    skillLookup: (id) => skills.get(id),
  });
  const ended: TaskResult[] = [];
  scheduler.onTaskEnd((res) => ended.push(res));
  const resume = new TaskResumeController({
    scheduler,
    resumeDelayMs: 20,
    isAreaSafe: () => true,
  });
  resume.start();

  const rev = scheduler.beginIntent('host-collect', 'command');
  const sid = scheduler.sessionId();
  scheduler.submit({
    taskId: 'chat-collect-1',
    skillId: 'collect_blocks',
    params: { block: 'oak_log', count: 10 },
    priority: PRIORITY.Player,
    origin: 'player',
    sessionId: sid,
    intentRevision: rev,
  });
  resume.notePlayerTask({
    taskId: 'chat-collect-1',
    skillId: 'collect_blocks',
    params: { block: 'oak_log', count: 10 },
    sessionId: sid,
    intentRevision: rev,
  });
  await waitFor(() => collectRuns.length === 1);

  scheduler.submit({
    taskId: 'reflex-selfDefense-2',
    skillId: 'reflex_self_defense',
    params: {},
    priority: PRIORITY.Reflex,
    origin: 'reflex',
    interrupt: 'all',
  });
  await waitFor(() => typeof releaseReflex === 'function');
  releaseReflex();

  await waitFor(() => collectRuns.length === 2);
  assert.deepEqual(collectRuns, [10, 6]);
  await waitFor(() => ended.some((r) => r.taskId.startsWith('resume-collect_blocks-') && r.status === 'success'));
  resume.stop();
});

test('PlanExecutor seamlessly resumes a step preempted by P0 reflex and merges progress', async () => {
  const { bot } = createFakeBot();
  const mineCounts: number[] = [];
  let crafted = false;
  let releaseReflex!: () => void;

  const mineSkill: SkillDefinition<any> = {
    id: 'mine_blocks',
    title: 'mine',
    description: 'mine blocks',
    interruptible: true,
    maxRuntimeMs: 60_000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run(_ctx, params, signal) {
      mineCounts.push(params.count);
      if (mineCounts.length === 1) {
        await new Promise<void>((resolve) => {
          signal.addEventListener('abort', () => resolve(), { once: true });
        });
        return { ok: false, reason: 'aborted', metrics: { mined: 1 }, data: { mined: 1 } };
      }
      return { ok: true, metrics: { mined: params.count }, data: { mined: params.count } };
    },
  };

  const craftSkill: SkillDefinition<any> = {
    id: 'craft_item',
    title: 'craft',
    description: 'craft item',
    interruptible: true,
    maxRuntimeMs: 60_000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run() {
      crafted = true;
      return { ok: true, data: { kind: 'craft', item: 'stone_sword', actualCount: 1 } };
    },
  };

  const reflexSkill: SkillDefinition<any> = {
    id: 'reflex_guard_host',
    title: 'guard host',
    description: 'combat',
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    async run() {
      await new Promise<void>((resolve) => {
        releaseReflex = resolve;
      });
      return { ok: true };
    },
  };

  const skills = new Map<string, SkillDefinition<any>>([
    ['mine_blocks', mineSkill],
    ['craft_item', craftSkill],
    ['reflex_guard_host', reflexSkill],
  ]);
  const scheduler = new TaskScheduler({
    bot,
    hostPlayer: 'Owner',
    observation: () => ({} as any),
    idleCheck: () => true,
    skillLookup: (id) => skills.get(id),
  });
  const plans = new PlanExecutor({
    scheduler,
    ledger: new PlanLedger(),
    skillLookup: (id) => (id.startsWith('reflex_') ? undefined : skills.get(id)),
  });

  const rev = scheduler.beginIntent('host-craft-sword', 'command');
  const sid = scheduler.sessionId();
  const accepted = plans.accept({
    schemaVersion: '1',
    sessionId: sid,
    intentRevision: rev,
    requestId: 'req-resume-1',
    planId: 'plan-resume-1',
    steps: [
      { taskId: 'step-mine', skillId: 'mine_blocks', params: { block: 'stone', count: 2 } },
      { taskId: 'step-craft', skillId: 'craft_item', params: { item: 'stone_sword', count: 1 } },
    ],
  });
  assert.equal(accepted.ok, true);
  await waitFor(() => mineCounts.length === 1);

  // Interrupt step 0 with P0 reflex.
  scheduler.submit({
    taskId: 'reflex-guardHost-1',
    skillId: 'reflex_guard_host',
    params: {},
    priority: PRIORITY.Reflex,
    origin: 'reflex',
    interrupt: 'all',
  });
  await waitFor(() => typeof releaseReflex === 'function');
  releaseReflex();

  // Plan should resume remaining 1 stone and finish step 1 (craft_item).
  await waitFor(() => plans.get('plan-resume-1')?.status === 'done');
  const finalPlan = plans.get('plan-resume-1')!;
  assert.deepEqual(mineCounts, [2, 1]);
  assert.equal(crafted, true);
  assert.equal(finalPlan.steps[0]!.result?.metrics?.mined, 2);
  assert.equal(finalPlan.steps[1]!.status, 'success');
  plans.dispose();
});
