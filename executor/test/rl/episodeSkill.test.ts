import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, type FakeBotHarness } from '../helpers/fakeBot.js';
import {
  EpisodeChannel,
  RL_EPISODE_SKILL_ID,
  registerPendingEpisodeChannel,
  rlCombatEpisodeSkill,
} from '../../src/rl/episodeSkill.js';
import { SKILLS } from '../../src/skills/registry.js';
import type { SkillContext } from '../../src/core/types.js';

function ctxFor(harness: FakeBotHarness, shared = new Map<string, unknown>()): SkillContext {
  return {
    bot: harness.bot,
    hostPlayer: 'Owner',
    shared,
    observation: () => ({}) as any,
    log: () => undefined,
    telemetry: { mark: () => undefined },
    track: <T>(promise: Promise<T>): Promise<T> => promise,
  };
}

test('rl_combat_episode is internal, interruptible, and bounded', () => {
  assert.equal(rlCombatEpisodeSkill.id, 'rl_combat_episode');
  assert.equal(rlCombatEpisodeSkill.id, RL_EPISODE_SKILL_ID);
  assert.equal(rlCombatEpisodeSkill.interruptible, true);
  assert.equal(rlCombatEpisodeSkill.maxRuntimeMs, 120000);
  assert.equal(rlCombatEpisodeSkill.cleanupMs, 3000);
  assert.ok(!SKILLS.some((skill) => skill.id === RL_EPISODE_SKILL_ID), 'not part of the public thirteen');
  assert.deepEqual(rlCombatEpisodeSkill.preconditions({} as any), { ok: true, reasons: [] });
  assert.equal((rlCombatEpisodeSkill.paramsSchema as any).additionalProperties, false);
});

test('the episode skill claims the channel, applies commands, and releases the body', async () => {
  const harness = createFakeBot();
  const shieldCalls: Array<{ method: 'activate' | 'deactivate'; offHand?: boolean }> = [];
  const activate = harness.bot.activateItem.bind(harness.bot);
  const deactivate = harness.bot.deactivateItem.bind(harness.bot);
  harness.bot.activateItem = (offHand?: boolean) => {
    shieldCalls.push({ method: 'activate', offHand });
    return activate(offHand);
  };
  harness.bot.deactivateItem = (offHand?: boolean) => {
    shieldCalls.push({ method: 'deactivate', offHand });
    return deactivate(offHand);
  };
  const channel = new EpisodeChannel('rl-1-1');
  registerPendingEpisodeChannel(channel);
  const controller = new AbortController();
  const ctx = ctxFor(harness);
  const run = rlCombatEpisodeSkill.run(ctx, {} as never, controller.signal);
  await channel.waitReady();
  assert.equal(ctx.shared.get('rl:episode-channel:v1'), channel);

  await channel.request({ kind: 'controls', clear: true, forward: true });
  assert.equal(harness.bot.getControlState('forward'), true);

  const look = await channel.request({ kind: 'look', yawDeltaDeg: 15, pitchDeltaDeg: 10 });
  assert.equal(look.ok, true);
  assert.ok(Math.abs((harness.bot as any).entity.yaw - (15 * Math.PI) / 180) < 1e-6);
  assert.ok(Math.abs((harness.bot as any).entity.pitch - (10 * Math.PI) / 180) < 1e-6);

  const clamped = await channel.request({ kind: 'look', yawDeltaDeg: 0, pitchDeltaDeg: 0 });
  assert.equal(clamped.ok, true);

  const shield = await channel.request({ kind: 'shield', on: true });
  assert.equal(shield.ok, true);
  assert.deepEqual(shieldCalls.at(-1), { method: 'activate', offHand: true });

  const finish = await channel.request({ kind: 'finish', reason: 'done' });
  assert.equal(finish.ok, true);
  const result = await run;
  assert.equal(result.ok, true);
  assert.equal(harness.bot.getControlState('forward'), false);
  assert.ok(shieldCalls.some((call) => call.method === 'deactivate'), 'the shield is released on finish');
  assert.equal(ctx.shared.has('rl:episode-channel:v1'), false);
});

test('cancel clears controls, releases the shield and stops pvp', async () => {
  const harness = createFakeBot();
  const channel = new EpisodeChannel('rl-2-2');
  registerPendingEpisodeChannel(channel);
  const ctx = ctxFor(harness);
  const controller = new AbortController();
  const run = rlCombatEpisodeSkill.run(ctx, {} as never, controller.signal);
  await channel.waitReady();
  await channel.request({ kind: 'controls', clear: true, forward: true, left: true });
  await channel.request({ kind: 'shield', on: true });
  assert.equal(harness.bot.getControlState('forward'), true);

  rlCombatEpisodeSkill.cancel?.(ctx, {} as never, 'host-stop');
  assert.equal(harness.bot.getControlState('forward'), false);
  assert.equal((harness.bot as any).activeItem, false);
  assert.equal(harness.calls.pvpStop, 1);
  const result = await run;
  assert.equal(result.ok, true);
  assert.equal(channel.isClosed(), true);
});

test('without a pending channel the skill refuses to take the body', async () => {
  const harness = createFakeBot();
  const controller = new AbortController();
  const result = await rlCombatEpisodeSkill.run(ctxFor(harness), {} as never, controller.signal);
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /no_pending_rl_episode_channel/);
});
