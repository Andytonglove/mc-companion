/**
 * equip_item: slot inference, best-armour ordering, curse refusal and actual
 * slot verification (spec 7.7).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { equipItemSkill } from '../../src/skills/equipment.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

async function equip(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown>) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(equipItemSkill.run(ctx, params as any, signal), 5000, 'equip_item');
}

function inventoryItem(harness: ReturnType<typeof createFakeBot>, name: string): any {
  return harness.bot.inventory.slots.find((slot: any) => slot && slot.name === name);
}

test('equip_item: sword goes to hand and the actual slot is read back', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'apple', count: 1 },
      { name: 'iron_sword', count: 1 },
    ],
  });
  const result = await equip(harness, { item: 'iron_sword' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'equipped');
  assert.equal(data.item, 'iron_sword');
  assert.equal(data.slot, 'hand');
  assert.equal(data.equipment.hand, 'iron_sword');
  assert.equal(harness.calls.equip.length, 1);
  assert.equal(harness.calls.equip[0]!.destination, 'hand');
});

test('equip_item: omitted slot is inferred from the armour type', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'diamond_helmet', count: 1 }] });
  const result = await equip(harness, { item: 'diamond_helmet' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.slot, 'head');
  assert.equal(data.equipment.head, 'diamond_helmet');
});

test('equip_item: shield is inferred to the off-hand', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'shield', count: 1 }] });
  const result = await equip(harness, { item: 'shield' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.slot, 'off-hand');
  assert.equal(data.equipment['off-hand'], 'shield');
});

test('equip_item: armour cannot be forced into the hand slot', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_helmet', count: 1 }] });
  const result = await equip(harness, { item: 'iron_helmet', slot: 'hand' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /must be equipped in head/);
  assert.equal(harness.calls.equip.length, 0);
});

test('equip_item: best_armor picks the best material per slot and turtle helmet separately', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'leather_boots', count: 1 },
      { name: 'iron_chestplate', count: 1 },
      { name: 'diamond_chestplate', count: 1 },
      { name: 'turtle_helmet', count: 1 },
      { name: 'diamond_helmet', count: 1 },
    ],
  });
  const result = await equip(harness, { mode: 'best_armor' });
  assert.equal(result.ok, true);
  const equipment = (result.data as any).equipment;
  assert.equal(equipment.head, 'diamond_helmet');
  assert.equal(equipment.torso, 'diamond_chestplate');
  assert.equal(equipment.feet, 'leather_boots');
  assert.equal(equipment.legs, null);
  assert.equal((result.data as any).mode, 'best_armor');
});

test('equip_item: curse of binding is refused without moving the item', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_chestplate', count: 1 }] });
  const item = inventoryItem(harness, 'iron_chestplate');
  item.enchants = [{ name: 'binding_curse', lvl: 1 }];
  const result = await equip(harness, { item: 'iron_chestplate' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /curse_of_binding/);
  assert.equal(harness.calls.equip.length, 0);
});

test('equip_item: unreadable enchant data is refused conservatively', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'diamond_chestplate', count: 1 }] });
  const item = inventoryItem(harness, 'diamond_chestplate');
  Object.defineProperty(item, 'enchants', {
    configurable: true,
    get(): never {
      throw new Error('cannot parse enchantments');
    },
  });
  const result = await equip(harness, { item: 'diamond_chestplate' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /unreadable_enchantments/);
  assert.equal(harness.calls.equip.length, 0);
});

test('equip_item: a resolved equip promise alone is not success when the slot did not change', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_helmet', count: 1 }] });
  harness.bot.equip = async (): Promise<void> => {
    /* resolves without moving anything */
  };
  const result = await equip(harness, { item: 'iron_helmet' });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'equip_not_verified');
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
});

test('equip_item: replacing a cursed equipped item is refused', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'iron_chestplate', count: 1 },
      { name: 'diamond_chestplate', count: 1 },
    ],
  });
  const iron = inventoryItem(harness, 'iron_chestplate');
  iron.enchants = [{ name: 'binding_curse', lvl: 1 }];
  await harness.bot.equip(iron, 'torso');
  const result = await equip(harness, { item: 'diamond_chestplate' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /curse_of_binding/);
  assert.equal(harness.calls.equip.length, 1); // only the setup equip
});

test('equip_item: item and mode are mutually exclusive', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const result = await equip(harness, { item: 'iron_sword', mode: 'best_armor' });
  assert.equal(result.ok, false);
  assert.equal(harness.calls.equip.length, 0);
});

test('equip_item: missing inventory item is refused by preconditions', () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 1 }] });
  const { ctx } = makeContext(harness);
  const pre = equipItemSkill.preconditions(ctx, { item: 'iron_sword' });
  assert.equal(pre.ok, false);
  assert.match(pre.reasons.join(';'), /not in the inventory/);
});

test('equip_item: equipping the already-worn item is an idempotent success', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_helmet', count: 1 }] });
  await equip(harness, { item: 'iron_helmet' });
  const callsBefore = harness.calls.equip.length;
  const result = await equip(harness, { item: 'iron_helmet' });
  assert.equal(result.ok, true);
  assert.equal((result.data as any).alreadyEquipped, true);
  assert.equal(harness.calls.equip.length, callsBefore);
});

test('equip_item: best_armor never downgrades an already-equipped better piece', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'iron_chestplate', count: 1 },
      { name: 'diamond_chestplate', count: 1 },
      { name: 'apple', count: 1 },
    ],
  });
  const diamond = inventoryItem(harness, 'diamond_chestplate');
  await harness.bot.equip(diamond, 'torso');
  const callsBefore = harness.calls.equip.length;
  const result = await equip(harness, { mode: 'best_armor' });
  assert.equal(result.ok, true);
  assert.equal((result.data as any).equipment.torso, 'diamond_chestplate');
  assert.equal(harness.calls.equip.length, callsBefore);
});
