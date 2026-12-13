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
  assert.equal(built.payload.selfEquip.length, 12);
  assert.deepEqual(built.payload.selfEquip.slice(0, 4), [1, 0.6, 0.6, 1]);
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

test('reflex combat equips best weapon and shield and swings at swooping phantom in 3D reach', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'wooden_sword', count: 1 },
      { name: 'iron_sword', count: 1 },
      { name: 'shield', count: 1 },
    ],
  });
  const bot: any = harness.bot;
  bot.inventory.slots = new Array(46).fill(null);
  bot.heldItem = { name: 'wooden_sword' };
  const equipped: Array<[string, string]> = [];
  bot.equip = (item: any, dest: string) => {
    equipped.push([item.name, dest]);
    if (dest === 'hand') bot.heldItem = item;
    if (dest === 'off-hand') bot.inventory.slots[45] = item;
  };
  const attacked: number[] = [];
  bot.attack = (ent: any) => { attacked.push(ent.id); };

  const highPhantom = harness.spawnEntity({ name: 'phantom', type: 'mob', position: { x: 0.5, y: 72, z: 0 } });
  (highPhantom as any).height = 0.5;
  const lowPhantom = harness.spawnEntity({ name: 'phantom', type: 'mob', position: { x: 1.5, y: 66, z: 0 } });
  (lowPhantom as any).height = 0.5;

  // Ground-trained policy with atk=0 should still opportunistically hit low swooping phantom,
  // and never whiff at a phantom 8 blocks above.
  const state = createNvnCombatBodyState();
  const highBuilt = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
    priorityTargetId: highPhantom.id,
  });
  const highOut = await applyNvnCombatAction(bot, [1, 1, 0, 0, 0, 0, 0, 0], highBuilt, state, { now: 1000 });
  assert.equal(highOut.attackedEntityId, null);

  const mock = makeMockPolicy(() => ({ action: [1, 1, 0, 0, 0, 0, 0, 0] }));
  const { ctx, signal } = makeContext(harness);
  ctx.nvnCombat = mock.port;
  const selfDef = REFLEX_SKILLS_BY_ID.get(REFLEX_SKILL_IDS.selfDefense)!;
  const res = await runWithTimeout(selfDef.run(ctx, { targetId: lowPhantom.id, durationMs: 80 }, signal), 3000, 'phantom_reflex');
  assert.equal(res.ok, true);
  assert.deepEqual(equipped, [['iron_sword', 'hand'], ['shield', 'off-hand']]);
  assert.ok(attacked.includes(lowPhantom.id));
});

test('Stage 0 obs & Sim-to-Real: 12-d selfEquip (food/damage/obstacles), axe raw[35], mob tier, and 4-way obstacle jump', async () => {
  const harness = createFakeBot({
    health: 20,
    food: 14,
    inventory: [
      { name: 'stone_axe', count: 1 },
      { name: 'cooked_beef', count: 4 },
    ],
  });
  const bot: any = harness.bot;
  bot.heldItem = { name: 'stone_axe' };
  bot.inventory.slots = new Array(46).fill(null);
  const controls: Record<string, boolean> = {};
  bot.setControlState = (k: string, v: boolean) => { controls[k] = v; };

  const brute = harness.spawnEntity({ name: 'piglin_brute', position: { x: 3, y: 64, z: 0 } });
  const state = createNvnCombatBodyState();

  const b1 = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
  });
  assert.equal(b1.payload.raw[35], 1, 'stone_axe should set raw[35] melee weapon flag');
  assert.equal(b1.payload.selfEquip[8], 1, 'cooked_beef should set has_food=1');
  assert.ok(Math.abs((b1.payload.selfEquip[9] ?? 0) - 0.7) < 1e-6, 'food=14 should normalize to 0.7');
  assert.equal(b1.payload.selfEquip[11], 0, 'initial step recent_damage should be 0');
  assert.equal(b1.payload.entities.find((e) => e.id === brute.id)?.weaponTier, 4);

  // Drop HP from 20 -> 15 and verify recent_damage is captured in raw[24] and selfEquip[11].
  bot.health = 15;
  const b2 = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
  });
  assert.ok(Math.abs((b2.payload.raw[24] ?? 0) - 0.25) < 1e-6);
  assert.ok(Math.abs((b2.payload.selfEquip[11] ?? 0) - 0.25) < 1e-6);

  // 4-way obstacle jump assist: back (raw[32]), left (raw[30]), right (raw[31]).
  b2.payload.raw[29] = 0;
  b2.payload.raw[30] = 0;
  b2.payload.raw[31] = 0;
  b2.payload.raw[32] = 1; // block behind
  await applyNvnCombatAction(bot, [1, 2, 0, 0, 0, 0, 0, 0], b2, state, { now: 1000 });
  assert.equal(controls.back, true);
  assert.equal(controls.jump, true, 'backing into a 1-block ledge must trigger jump assist');

  b2.payload.raw[32] = 0;
  b2.payload.raw[30] = 1; // block on left
  await applyNvnCombatAction(bot, [1, 0, 1, 0, 0, 0, 0, 0], b2, state, { now: 1100 });
  assert.equal(controls.left, true);
  assert.equal(controls.jump, true, 'strafing left into a 1-block ledge must trigger jump assist');

  b2.payload.raw[30] = 0;
  b2.payload.raw[31] = 1; // block on right
  await applyNvnCombatAction(bot, [1, 0, 2, 0, 0, 0, 0, 0], b2, state, { now: 1200 });
  assert.equal(controls.right, true);
  assert.equal(controls.jump, true, 'strafing right into a 1-block ledge must trigger jump assist');

  b2.payload.raw[31] = 0;
  await applyNvnCombatAction(bot, [1, 2, 0, 0, 0, 0, 0, 0], b2, state, { now: 1300 });
  assert.equal(controls.jump, false, 'clear path must not trigger spurious jump');
});

test('Stage 2: 2.5D 11x11 terrainGrid encoding and use-head food eating with melee interrupt', async () => {
  const harness = createFakeBot({
    position: { x: 0, y: 64, z: 0 },
    health: 12,
    food: 14,
    inventory: [
      { name: 'iron_sword', count: 1 },
      { name: 'cooked_beef', count: 4 },
    ],
  });
  const bot: any = harness.bot;
  bot.entity.yaw = 0; // forward = (0, -1), right = (1, 0)
  bot.heldItem = { name: 'iron_sword' };
  bot.inventory.slots = new Array(46).fill(null);

  // Place a solid floor, a 2-block cover pillar 2 blocks ahead (0, 64..65, -2),
  // a cave ceiling overhead (0, 66, 0), and a magma hazard 2 blocks behind (0, 63, 2).
  harness.setBlock('stone', { x: 0, y: 63, z: 0 });
  harness.setBlock('cobblestone', { x: 0, y: 64, z: -2 });
  harness.setBlock('cobblestone', { x: 0, y: 65, z: -2 });
  harness.setBlock('deepslate', { x: 0, y: 66, z: 0 });
  harness.setBlock('magma_block', { x: 0, y: 63, z: 2 });

  const farZombie = harness.spawnEntity({ name: 'zombie', position: { x: 0, y: 64, z: -5 } });
  const state = createNvnCombatBodyState();
  const built = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
  });
  const g = built.payload.terrainGrid!;
  assert.equal(g.length, 5 * 11 * 11);
  const plane = 121;
  // Center (r=5, c=5): floor_solid=1, ceil_solid=1
  assert.equal(g[5 * 11 + 5], 1, 'floor_solid at center');
  assert.equal(g[3 * plane + 5 * 11 + 5], 1, 'ceil_solid overhead');
  // 2 blocks ahead -> r=3, c=5: feet_solid=1, head_solid=1
  assert.equal(g[plane + 3 * 11 + 5], 1, 'pillar feet_solid 2 blocks ahead');
  assert.equal(g[2 * plane + 3 * 11 + 5], 1, 'pillar head_solid 2 blocks ahead');
  // 2 blocks behind -> r=7, c=5: hazard=1 (magma_block)
  assert.equal(g[4 * plane + 7 * 11 + 5], 1, 'magma hazard 2 blocks behind');

  // Test 8th action head `use=1`: starts eating at safe distance (> 2.4 blocks) and does not re-activate.
  let activateCalls = 0;
  let deactivateCalls = 0;
  const equipped: string[] = [];
  bot.equip = (item: any, dest: string) => {
    equipped.push(`${item.name}:${dest}`);
    if (dest === 'hand') bot.heldItem = item;
  };
  bot.activateItem = () => { activateCalls += 1; };
  bot.deactivateItem = () => { deactivateCalls += 1; };

  await applyNvnCombatAction(bot, [1, 2, 0, 0, 0, 0, 0, 1], built, state, { now: 1000 });
  await applyNvnCombatAction(bot, [1, 2, 0, 0, 0, 0, 0, 1], built, state, { now: 1100 });
  assert.equal(state.eatingFood, true);
  assert.equal(activateCalls, 1, 'eating must stay stateful without resetting timer');
  assert.equal(equipped[0], 'cooked_beef:hand');

  // Stop eating when enemy closes in (<= 2.4) or use=0: deactivates and re-equips iron_sword.
  (farZombie as any).position.z = -1.8;
  const closeBuilt = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0, y: 64, z: 0 },
    radius: 16,
    state,
  });
  await applyNvnCombatAction(bot, [1, 2, 0, 0, 0, 0, 0, 1], closeBuilt, state, { now: 1200 });
  assert.equal(state.eatingFood, false);
  assert.equal(deactivateCalls, 1);
  assert.equal(bot.heldItem.name, 'iron_sword', 'must re-equip best melee weapon after canceling eat');
});

test('applyNvnCombatAction: Safe Action Shield blocks cliff backpedal and dry-to-water entry while preserving safe strafe', async () => {
  const harness = createFakeBot({ position: { x: 0.5, y: 64, z: 0.5 }, inventory: [{ name: 'iron_sword', count: 1 }] });
  const bot: any = harness.bot;
  bot.entity.yaw = 0; // facing North (-Z): back is +Z, left is -X, right is +X
  // Build stone floor under bot and to the left (-X), cliff drop to the rear (+Z), water to the right (+X).
  for (let x = -3; x <= 0; x += 1) {
    harness.setBlock('stone', { x, y: 63, z: 0 });
    harness.setBlock('stone', { x, y: 63, z: -1 });
    harness.setBlock('stone', { x, y: 63, z: -2 });
  }
  harness.setBlock('water', { x: 1, y: 63, z: 0 });
  harness.setBlock('water', { x: 2, y: 63, z: 0 });
  // Rear (+Z = 1, 2) has NO solid blocks at y=63, 62, 61 -> >=3 block cliff drop!

  const controls: Record<string, boolean> = {};
  bot.setControlState = (k: string, v: boolean) => { controls[k] = v; };
  // Keep yaw at 0 when lookAt is called
  bot.lookAt = async () => {};

  const pillager = harness.spawnEntity({ name: 'pillager', position: { x: 0.5, y: 64, z: -4 } });
  const state = createNvnCombatBodyState();
  const built = buildLiveNvnPayload(bot, {
    hostPlayer: 'Host',
    allowedHostiles: new Set(HOSTILE_WHITELIST),
    anchor: { x: 0.5, y: 64, z: 0.5 },
    radius: 16,
    state,
  });

  // 1. Policy outputs back=2 + left=1 + jump=1 -> cliff blocks `back` & `jump` & enables `sneak`, while safe `left` stays active!
  await applyNvnCombatAction(bot, [1, 2, 1, 0, 0, 1, 0, 0], built, state, { now: 1000 });
  assert.equal(controls.back, false, 'backpedal off cliff must be blocked');
  assert.equal(controls.left, true, 'safe lateral strafe along edge must stay enabled');
  assert.equal(controls.jump, false, 'jump near cliff edge must be cancelled');
  assert.equal(controls.sneak, true, 'sneak edge-lock must engage when cliff-blocked');

  // 2. Policy outputs right=2 toward water -> blocked before stepping into river!
  await applyNvnCombatAction(bot, [1, 0, 2, 0, 0, 0, 0, 0], built, state, { now: 1100 });
  assert.equal(controls.right, false, 'strafing from dry land into water must be blocked');
  assert.equal(controls.sneak, false);

  // 3. Policy outputs forward=1 onto solid ground -> allowed normally!
  await applyNvnCombatAction(bot, [1, 1, 0, 0, 0, 0, 1, 0], built, state, { now: 1200 });
  assert.equal(controls.forward, true);
  assert.equal(controls.sprint, true);
  assert.equal(controls.sneak, false);
  assert.ok(pillager.id > 0);
});
