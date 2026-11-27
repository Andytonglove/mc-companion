/**
 * Phase 4 tests: NvN live policy integration into executor config, attack_mob,
 * and guardHost / selfDefense reflexes (including automatic mineflayer-pvp fallback).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { ConfigError, loadConfig } from '../../src/config.js';
import {
  applyNvnCombatAction,
  buildLiveNvnPayload,
  clearNvnCombatControls,
  createNvnCombatBodyState,
  type LiveNvnBotPayload,
  type NvnPolicyActionResult,
  type NvnPolicyPort,
} from '../../src/rl/nvnPolicyCombat.js';
import { attackMobSkill, HOSTILE_WHITELIST } from '../../src/skills/combat.js';
import { REFLEX_SKILLS_BY_ID, REFLEX_SKILL_IDS } from '../../src/reflex/modes.js';
import { createFakeBot } from '../helpers/fakeBot.js';
import { makeContext, runWithTimeout } from '../skills/skillCtx.js';

function makeMockPolicy(
  handler: (botId: string, payload: LiveNvnBotPayload) => NvnPolicyActionResult | null,
  resetOk = true,
): { port: NvnPolicyPort; resets: string[][]; calls: LiveNvnBotPayload[] } {
  const resets: string[][] = [];
  const calls: LiveNvnBotPayload[] = [];
  const port: NvnPolicyPort = {
    async reset(botIds: string[]) {
      resets.push([...botIds]);
      return resetOk;
    },
    async act(botId: string, payload: LiveNvnBotPayload) {
      calls.push(payload);
      return handler(botId, payload);
    },
    close() {
      // noop
    },
  };
  return { port, resets, calls };
}

test('config: MC_NVN_POLICY_* defaults to null and validates when set', () => {
  const base = loadConfig({});
  assert.equal(base.nvnPolicy, null);

  const enabled = loadConfig({
    MC_NVN_POLICY_PORT: '8940',
    MC_NVN_POLICY_HOST: '127.0.0.1',
    MC_NVN_POLICY_TIMEOUT_MS: '120',
    MC_NVN_CHASE_GUARD: 'false',
  });
  assert.deepEqual(enabled.nvnPolicy, {
    host: '127.0.0.1',
    port: 8940,
    timeoutMs: 120,
    chaseGuard: false,
  });

  assert.throws(
    () => loadConfig({ MC_NVN_POLICY_PORT: '99999', MC_NVN_POLICY_TIMEOUT_MS: '5' }),
    (err: unknown) => err instanceof ConfigError && err.problems.length === 2,
  );
});

test('buildLiveNvnPayload encodes host as ally, boosts priority target, and populates selfEquip', () => {
  const harness = createFakeBot({
    inventory: [{ name: 'iron_sword', count: 1 }],
  });
  const bot: any = harness.bot;
  bot.heldItem = { name: 'iron_sword' };
  bot.inventory.slots = new Array(46).fill(null);
  bot.inventory.slots[45] = { name: 'shield' };
  bot.inventory.slots[6] = { name: 'iron_chestplate' };

  const host = harness.spawnEntity({ name: 'player', type: 'player', username: 'Host', position: { x: -3, y: 64, z: 0 } });
  bot.players = { Host: { username: 'Host', entity: host } };
  const nearZombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const farSkeleton = harness.spawnEntity({ name: 'skeleton', position: { x: 6, y: 64, z: 1 } });

  const state = createNvnCombatBodyState();
  const built = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
    priorityTargetId: farSkeleton.id,
  });

  assert.equal(built.payload.raw.length, 40);
  assert.deepEqual(built.payload.selfEquip, [1, 0.6, 0.6, 1]);
  assert.equal(built.payload.entities.length, 3);
  const [e0, e1, e2] = built.payload.entities;
  assert.ok(e0 && e1 && e2);
  // Priority target first, then other hostile, then host as ally.
  assert.equal(e0.id, farSkeleton.id);
  assert.equal(e0.isAlly, false);
  assert.equal(e0.bow, 1);
  assert.equal(e1.id, nearZombie.id);
  assert.equal(e2.id, host.id);
  assert.equal(e2.isAlly, true);
  assert.equal(e2.isPlayer, true);
});

test('applyNvnCombatAction respects offhand shield presence, stateful hold, and wilderness step jump', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const bot: any = harness.bot;
  bot.heldItem = { name: 'iron_sword' };
  bot.inventory.slots = new Array(46).fill(null); // no shield
  let activateCalls = 0;
  let deactivateCalls = 0;
  const controls: Record<string, boolean> = {};
  bot.activateItem = () => { activateCalls += 1; };
  bot.deactivateItem = () => { deactivateCalls += 1; };
  bot.setControlState = (k: string, v: boolean) => { controls[k] = v; };

  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 65, z: 0 } }); // dy = +1 -> step up!
  const state = createNvnCombatBodyState();
  const built = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
  });

  // Without shield: shield=1 must NOT call activateItem, and dy=+1 triggers jump assist.
  await applyNvnCombatAction(bot, [1, 1, 0, 0, 1, 0, 1, 0], built, state, { now: 1000 });
  assert.equal(activateCalls, 0);
  assert.equal(state.shieldRaised, false);
  assert.equal(controls.jump, true);
  assert.equal(controls.sprint, true);

  // With shield equipped: raises once and stays raised on next step without re-calling activateItem.
  bot.inventory.slots[45] = { name: 'shield' };
  await applyNvnCombatAction(bot, [1, 1, 0, 0, 1, 0, 1, 0], built, state, { now: 1100 });
  await applyNvnCombatAction(bot, [1, 1, 0, 0, 1, 0, 1, 0], built, state, { now: 1200 });
  assert.equal(activateCalls, 1);
  assert.equal(state.shieldRaised, true);
  assert.equal(controls.sprint, false);

  clearNvnCombatControls(bot, state);
  assert.equal(deactivateCalls, 1);
  assert.equal(state.shieldRaised, false);
  assert.equal(controls.forward, false);
  assert.equal(controls.jump, false);
  assert.ok(zombie.id > 0);
});

test('attack_mob uses NvN policy when configured and credits kill on entityDead', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const bot: any = harness.bot;
  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  let swings = 0;
  bot.attack = (ent: any) => {
    swings += 1;
    if (ent.id === zombie.id) {
      delete bot.entities[zombie.id];
      harness.emit('entityDead', zombie);
    }
  };
  const mock = makeMockPolicy(() => ({ action: [1, 1, 1, 1, 0, 1, 1, 0], roles: [0.5, 0.5] }));
  const { ctx, signal } = makeContext(harness);
  ctx.nvnCombat = mock.port;

  const result = await runWithTimeout(
    attackMobSkill.run(ctx, { target: 'zombie', count: 1, radius: 16 }, signal),
    5000,
    'attack_mob_nvn',
  );
  assert.equal(result.ok, true);
  assert.equal((result.data as any).controller, 'nvn_policy');
  assert.deepEqual((result.data as any).killed, [{ id: zombie.id, name: 'zombie' }]);
  assert.equal(mock.resets.length, 1);
  assert.ok(mock.calls.length >= 1);
  assert.equal(swings, 1);
  // mineflayer-pvp was NOT needed
  assert.deepEqual(harness.calls.pvpAttack, []);
});

test('attack_mob seamlessly falls back to mineflayer-pvp when NvN policy is unavailable', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const failing = makeMockPolicy(() => null, false);
  const { ctx, signal } = makeContext(harness);
  ctx.nvnCombat = failing.port;

  const result = await runWithTimeout(
    attackMobSkill.run(ctx, { target: 'zombie', count: 1, radius: 16 }, signal),
    5000,
    'attack_mob_fallback',
  );
  assert.equal(result.ok, true);
  assert.equal((result.data as any).controller, undefined);
  assert.deepEqual((result.data as any).killed, [{ id: zombie.id, name: 'zombie' }]);
  assert.deepEqual(harness.calls.pvpAttack, [zombie.id]);
});

test('reflex guardHost and selfDefense use NvN policy when configured and fall back cleanly', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const bot: any = harness.bot;
  let nvnAttacks = 0;
  bot.attack = () => { nvnAttacks += 1; };
  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });

  const mock = makeMockPolicy(() => ({ action: [1, 1, 0, 1, 0, 0, 1, 0] }));
  const { ctx, signal } = makeContext(harness);
  ctx.nvnCombat = mock.port;

  const guard = REFLEX_SKILLS_BY_ID.get(REFLEX_SKILL_IDS.guardHost)!;
  const r1 = await runWithTimeout(guard.run(ctx, { targetId: zombie.id, durationMs: 120 }, signal), 3000, 'guard_nvn');
  assert.equal(r1.ok, true);
  assert.equal((r1.data as any).controller, 'nvn_policy');
  assert.ok(nvnAttacks >= 1);

  // When policy drops, selfDefense falls back to mineflayer-pvp.
  const failing = makeMockPolicy(() => null, false);
  ctx.nvnCombat = failing.port;
  const selfDef = REFLEX_SKILLS_BY_ID.get(REFLEX_SKILL_IDS.selfDefense)!;
  const r2 = await runWithTimeout(selfDef.run(ctx, { targetId: zombie.id, durationMs: 80 }, signal), 3000, 'selfdef_fb');
  assert.equal(r2.ok, true);
  assert.equal((r2.data as any).controller, undefined);
  assert.ok(harness.calls.pvpAttack.includes(zombie.id));
});
