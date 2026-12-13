/**
 * craft_item: whitelist, 2x2 vs 3x3, grouped overproduction, virtual-stock
 * shortages and 1.21.6 window/cursor discipline (spec 7.4).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot, registry } from '../helpers/fakeBot.js';
import { craftItemSkill } from '../../src/skills/crafting.js';
import {
  CRAFTABLE_ITEMS,
  MAX_OPERATIONS,
  MAX_RECIPE_VARIANTS,
  closeCraftingWindowAfterSync,
  planCrafting,
  createRecipeProvider,
  countMap,
  readCraftingWindowState,
} from '../../src/skills/craftingSupport.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

function platform(harness: ReturnType<typeof createFakeBot>): void {
  harness.fill('stone', { x: -8, y: 63, z: -8 }, { x: 8, y: 63, z: 8 });
  harness.fill('air', { x: -8, y: 64, z: -8 }, { x: 8, y: 66, z: 8 });
}

async function craft(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown>) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(craftItemSkill.run(ctx, params as any, signal), 10000, 'craft_item');
}

test('craft_item: wood is not planks; oak_log crafts oak_planks only', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 1 }] });
  const result = await craft(harness, { item: 'oak_planks', count: 4 });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'crafted');
  assert.equal(data.item, 'oak_planks');
  assert.equal(data.actualCount, 4);
  assert.equal(data.grid, '2x2');
  assert.deepEqual(harness.calls.craft, [{ name: 'oak_planks', count: 4 }]);
  assert.equal(harness.countItem('oak_log'), 0);
});

test('craft_item: grouped recipe rounds up, actualCount may exceed the request', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 1 }] });
  const result = await craft(harness, { item: 'oak_planks', count: 2 });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.requestedCount, 2);
  assert.equal(data.actualCount, 4);
});

test('craft_item: missing material fails before crafting or placing a table', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 1 }] });
  platform(harness);
  const result = await craft(harness, { item: 'wooden_sword' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /missing/);
  assert.equal(harness.calls.craft.length, 0);
  assert.equal(harness.calls.place.length, 0);
  assert.equal(harness.bot.currentWindow, null);
  assert.equal((result.data as any).kind, 'craft_failed');
});

test('craft_item: 2x2 stick craft uses the player inventory, never a table', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 2 }] });
  platform(harness);
  const result = await craft(harness, { item: 'stick' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.grid, '2x2');
  assert.equal(data.table, undefined);
  assert.equal(harness.calls.place.length, 0);
  assert.equal(harness.calls.openBlock.length, 0);
  assert.deepEqual(harness.calls.craft, [{ name: 'stick', count: 4 }]);
});

test('craft_item: 3x3 crafts and places a table when none is nearby', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 3 }] });
  platform(harness);
  const result = await craft(harness, { item: 'wooden_pickaxe' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'crafted');
  assert.equal(data.grid, '3x3');
  assert.ok(data.table && typeof data.table.x === 'number');
  assert.equal(harness.getBlock(data.table)?.name, 'crafting_table');
  assert.equal(harness.countItem('wooden_pickaxe'), 1);
  assert.ok(harness.calls.craft.some((entry) => entry.name === 'crafting_table'));
  assert.ok(harness.calls.place.length >= 1);
});

test('craft_item: an existing nearby table is reused', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 3 }] });
  platform(harness);
  harness.setBlock('crafting_table', { x: 2, y: 64, z: 1 });
  const result = await craft(harness, { item: 'wooden_sword' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.grid, '3x3');
  assert.deepEqual(data.table, { x: 2, y: 64, z: 1 });
  assert.equal(harness.calls.place.length, 0);
  assert.ok(!harness.calls.craft.some((entry) => entry.name === 'crafting_table'));
  assert.equal(harness.countItem('wooden_sword'), 1);
});

test('craft_item: items outside the finite whitelist are rejected', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'gold_ingot', count: 5 }] });
  const result = await craft(harness, { item: 'golden_sword' });
  assert.equal(result.ok, false);
  assert.equal(harness.calls.craft.length, 0);
  assert.equal((result.data as any).kind, 'craft_failed');
});

test('craft_item: schema rejects count 0 and >256; non-planks cap at 64', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 64 }] });
  const low = await craftItemSkill.run(
    makeContext(harness).ctx,
    { item: 'oak_planks', count: 0 } as any,
    makeContext(harness).signal,
  );
  assert.equal(low.ok, false);
  const high = await craft(harness, { item: 'oak_planks', count: 257 });
  assert.equal(high.ok, false);
  const tool = await craft(harness, { item: 'wooden_sword', count: 65 });
  assert.equal(tool.ok, false);
  assert.match(String(tool.reason), /count/);
});

test('craft_item: an open foreign window is refused before any craft', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  harness.bot.currentWindow = { id: 7, type: 'minecraft:chest', slots: [] };
  const result = await craft(harness, { item: 'oak_planks' });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'window_busy');
  assert.equal(harness.calls.craft.length, 0);
});

test('craftingSupport: finite whitelist contains planks/sticks/tools but no golden or netherite tools', () => {
  assert.equal(CRAFTABLE_ITEMS.has('oak_planks'), true);
  assert.equal(CRAFTABLE_ITEMS.has('stick'), true);
  assert.equal(CRAFTABLE_ITEMS.has('diamond_sword'), true);
  assert.equal(CRAFTABLE_ITEMS.has('iron_helmet'), true);
  assert.equal(CRAFTABLE_ITEMS.has('golden_sword'), false);
  assert.equal(CRAFTABLE_ITEMS.has('netherite_sword'), false);
  assert.equal(CRAFTABLE_ITEMS.has('oak_door'), true);
  assert.equal(CRAFTABLE_ITEMS.has('iron_door'), true);
  assert.equal(CRAFTABLE_ITEMS.has('torch'), true);
  assert.equal(CRAFTABLE_ITEMS.has('shears'), true);
  assert.equal(CRAFTABLE_ITEMS.has('bucket'), true);
  assert.equal(CRAFTABLE_ITEMS.has('bread'), true);
  assert.equal(CRAFTABLE_ITEMS.has('flint_and_steel'), true);
  assert.equal(CRAFTABLE_ITEMS.has('bow'), true);
  assert.equal(CRAFTABLE_ITEMS.has('arrow'), true);
  assert.equal(CRAFTABLE_ITEMS.has('white_bed'), true);
  assert.equal(MAX_OPERATIONS, 160);
  assert.equal(MAX_RECIPE_VARIANTS, 96);
});

test('craftingSupport: planner fails on shortage without consuming the virtual stock', () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 1 }] });
  const stock = countMap(harness.bot);
  const plan = planCrafting({
    item: 'iron_sword',
    count: 1,
    stock,
    recipes: createRecipeProvider(harness.bot),
    hasNearbyTable: true,
  });
  assert.equal(plan.ok, false);
  assert.ok(plan.ok === false && plan.shortages.some((entry) => entry.name === 'iron_ingot'));
  assert.equal(stock.get('oak_log'), 1);
});

test('craftingSupport: OR recipe alternatives pick best single shortage (cobblestone, not blackstone+deepslate)', () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'cobblestone', count: 1 },
      { name: 'stick', count: 2 },
    ],
  });
  const plan = planCrafting({
    item: 'stone_sword',
    count: 1,
    stock: countMap(harness.bot),
    recipes: createRecipeProvider(harness.bot),
    hasNearbyTable: true,
  });
  assert.equal(plan.ok, false);
  if (!plan.ok) {
    assert.deepEqual(plan.shortages, [{ name: 'cobblestone', count: 1 }]);
  }
});

test('craftingSupport: existing stock of the target does not cancel new output', () => {
  // craft_item counts NEW items (the executor verifies the inventory delta), so a
  // bot already holding 20 planks must still craft 16 when asked for 16.
  const harness = createFakeBot({
    inventory: [
      { name: 'oak_planks', count: 20 },
      { name: 'oak_log', count: 4 },
    ],
  });
  const plan = planCrafting({
    item: 'oak_planks',
    count: 16,
    stock: countMap(harness.bot),
    recipes: createRecipeProvider(harness.bot),
    hasNearbyTable: false,
  });
  assert.equal(plan.ok, true);
  if (!plan.ok) return;
  const planks = plan.groups.find((group) => group.item === 'oak_planks');
  assert.ok(planks, 'the target must be crafted from scratch');
  assert.equal(planks!.operations, 4);
  const logs = plan.consumed.find((entry) => entry.name === 'oak_log');
  assert.equal(logs?.count, 4);
});

test('craftingSupport: 3x3 plan includes the table cost when no table is nearby', () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  const plan = planCrafting({
    item: 'wooden_sword',
    count: 1,
    stock: countMap(harness.bot),
    recipes: createRecipeProvider(harness.bot),
    hasNearbyTable: false,
  });
  assert.equal(plan.ok, true);
  if (!plan.ok) return;
  assert.equal(plan.tablePlanned, true);
  assert.ok(plan.groups.some((group) => group.item === 'crafting_table'));
  assert.equal(plan.needsTable, true);
});

test('craftingSupport: closing a 3x3 window syncs before close', async () => {
  const harness = createFakeBot();
  const order: string[] = [];
  const window: any = {
    id: 3,
    type: 'minecraft:crafting',
    slots: [],
    selectedItem: { name: 'oak_planks', count: 2 },
    close(): void {
      order.push('close');
    },
  };
  harness.bot.currentWindow = window;
  harness.bot._syncWindow = async (): Promise<void> => {
    order.push('sync');
  };
  const { ctx } = makeContext(harness);
  const state = readCraftingWindowState(harness.bot);
  assert.equal(state.type, 'minecraft:crafting');
  assert.equal(state.cursor, 'oak_planks');
  await closeCraftingWindowAfterSync(ctx, harness.bot, window);
  assert.deepEqual(order, ['sync', 'close']);
  assert.equal(harness.bot.currentWindow, null);
});

test('craft_item: never auto-converts unrelated ingredients (iron_block is not smelted/crafted into ingots)', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_block', count: 1 }] });
  const result = await craft(harness, { item: 'iron_sword' });
  assert.equal(result.ok, false);
  const shortages = (result.data as any).shortages as Array<{ name: string }>;
  assert.ok(shortages.some((entry) => entry.name === 'iron_ingot'));
  assert.equal(harness.calls.craft.length, 0);
  assert.equal(harness.countItem('iron_block'), 1);
});

test('craft_item: reuses an existing crafting table up to 14 blocks away without crafting a duplicate', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 3 }] });
  harness.fill('stone', { x: -2, y: 63, z: -2 }, { x: 12, y: 63, z: 2 });
  harness.fill('air', { x: -2, y: 64, z: -2 }, { x: 12, y: 66, z: 2 });
  harness.setBlock('crafting_table', { x: 10, y: 64, z: 0 });
  const result = await craft(harness, { item: 'wooden_sword' });
  assert.equal(result.ok, true);
  assert.deepEqual((result.data as any).table, { x: 10, y: 64, z: 0 });
  assert.equal(harness.calls.place.length, 0);
  assert.ok(!harness.calls.craft.some((entry) => entry.name === 'crafting_table'));
});
