/**
 * attack_mob: whitelist/anchor rules, same-entity entityDead evidence and
 * always-stop cleanup (spec 7.6).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { attackMobSkill } from '../../src/skills/combat.js';
import { makeContext, runWithTimeout, delay } from './skillCtx.js';

async function attack(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown> = {}, ms = 5000) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(attackMobSkill.run(ctx, params as any, signal), ms, 'attack_mob');
}

test('attack_mob: kills a whitelisted zombie and reports the same entity id', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_sword', count: 1 }] });
  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const result = await attack(harness);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'combat');
  assert.deepEqual(data.killed, [{ id: zombie.id, name: 'zombie' }]);
  assert.equal(data.weapon, 'wooden_sword');
  assert.deepEqual(harness.calls.pvpAttack, [zombie.id]);
  assert.ok(harness.calls.pvpStop >= 1);
  assert.equal(harness.bot.pvp.target, null);
});

test('attack_mob: entityGone alone is not a kill', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_sword', count: 1 }] });
  harness.script.attackKills = false;
  harness.script.attackMs = 10;
  const zombie = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  setTimeout(() => {
    delete harness.bot.entities[zombie.id];
    harness.emit('entityGone', zombie);
  }, 40);
  const result = await attack(harness, { target: 'hostile' }, 3000);
  assert.equal(result.ok, false);
  assert.deepEqual((result.data as any).killed, []);
  assert.equal(result.effectState, 'unknown');
  assert.ok(harness.calls.pvpStop >= 1);
});

test('attack_mob: another mob entityDead is never credited', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_sword', count: 1 }] });
  harness.script.attackKills = false;
  harness.script.attackMs = 10;
  const target = harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const bystander = harness.spawnEntity({ name: 'zombie', position: { x: 4, y: 64, z: 0 } });
  setTimeout(() => {
    delete harness.bot.entities[bystander.id];
    harness.emit('entityDead', bystander);
    harness.emit('entityGone', bystander);
  }, 30);
  setTimeout(() => {
    delete harness.bot.entities[target.id];
    harness.emit('entityGone', target);
  }, 60);
  const result = await attack(harness, { target: 'hostile' }, 3000);
  assert.equal(result.ok, false);
  assert.deepEqual((result.data as any).killed, []);
  assert.deepEqual(harness.calls.pvpAttack, [target.id]);
});

test('attack_mob: specified weapon missing is rejected', () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_sword', count: 1 }] });
  const { ctx } = makeContext(harness);
  const pre = attackMobSkill.preconditions(ctx, { target: 'hostile', weapon: 'diamond_sword' });
  assert.equal(pre.ok, false);
  assert.match(pre.reasons.join(';'), /weapon_missing/);
});

test('attack_mob: specified weapon present is used instead of a better one', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'wooden_sword', count: 1 },
      { name: 'diamond_sword', count: 1 },
    ],
  });
  harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const result = await attack(harness, { weapon: 'wooden_sword' });
  assert.equal(result.ok, true);
  assert.equal((result.data as any).weapon, 'wooden_sword');
});

test('attack_mob: passive mobs and players are excluded', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  harness.spawnEntity({ name: 'cow', type: 'passive', position: { x: 2, y: 64, z: 0 } });
  harness.spawnEntity({
    name: 'zombie',
    type: 'player',
    username: 'Owner',
    position: { x: 3, y: 64, z: 0 },
  });
  const result = await attack(harness);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_target');
  assert.deepEqual((result.data as any).killed, []);
  assert.equal(harness.calls.pvpAttack.length, 0);
});

test('attack_mob: low health is refused by preconditions', () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }], health: 8 });
  const { ctx } = makeContext(harness);
  const pre = attackMobSkill.preconditions(ctx, {});
  assert.equal(pre.ok, false);
  assert.match(pre.reasons.join(';'), /health/);
});

test('attack_mob: targets outside the anchored radius are not chased', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  harness.spawnEntity({ name: 'zombie', position: { x: 40, y: 64, z: 0 } });
  const result = await attack(harness, { radius: 8 });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_target');
  assert.equal(harness.calls.pvpAttack.length, 0);
});

test('attack_mob: partial kills are preserved with count>1', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  harness.spawnEntity({ name: 'zombie', position: { x: 2, y: 64, z: 0 } });
  const result = await attack(harness, { count: 2 });
  assert.equal(result.ok, false);
  const data = result.data as any;
  assert.equal(data.requestedCount, 2);
  assert.equal(data.killed.length, 1);
  assert.equal(data.killed[0].name, 'zombie');
  assert.equal(result.reason, 'partial_kills');
});

test('attack_mob: explicitly named livestock can be hunted bare-handed while target=hostile still ignores them', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  await harness.bot.equip(harness.bot.inventory.items()[0], 'hand');
  harness.spawnEntity({ name: 'chicken', type: 'passive', position: { x: 2, y: 64, z: 0 } });
  const result = await attack(harness, { target: 'chicken', count: 1 });
  assert.equal(result.ok, true, result.reason ?? 'expected chicken hunt to succeed');
  const data = result.data as any;
  assert.equal(data.weapon, 'bare_hand');
  assert.equal(data.killed.length, 1);
  assert.equal(data.killed[0].name, 'chicken');
  assert.equal(harness.bot.heldItem, null, 'must switch off pickaxe to bare hand when hunting livestock without a weapon');
});
