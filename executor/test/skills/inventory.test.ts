/**
 * inventory aggregation tests (spec 4.3/7.1/7.2).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot, makeItem, type FakeBotHarness } from '../helpers/fakeBot.js';
import {
  countItems,
  inventorySkill,
  inventoryStacks,
  sumInventoryByName,
} from '../../src/skills/inventory.js';
import { compileParams } from '../../src/skills/params.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

/** Two oak_log stacks plus one apple stack, placed in separate slots. */
function seedDuplicateStacks(harness: FakeBotHarness): void {
  harness.setInventory([{ name: 'oak_log', count: 5 }]);
  harness.bot.inventory.slots[1] = makeItem('oak_log', 7);
  harness.bot.inventory.slots[2] = makeItem('apple', 3);
}

test('inventoryStacks keeps duplicate stacks and resolves slots', () => {
  const harness = createFakeBot();
  seedDuplicateStacks(harness);
  const stacks = inventoryStacks(harness.bot);
  assert.equal(stacks.length, 3);
  assert.deepEqual(stacks.map((stack) => stack.name), ['oak_log', 'oak_log', 'apple']);
  assert.deepEqual(
    stacks.filter((stack) => stack.name === 'oak_log').map((stack) => stack.count),
    [5, 7],
  );
  for (const stack of stacks) assert.ok(stack.slot >= 0, `slot must be resolved for ${stack.name}`);
});

test('sumInventoryByName and countItems aggregate across slots', () => {
  const harness = createFakeBot();
  seedDuplicateStacks(harness);
  const sums = sumInventoryByName(harness.bot);
  assert.equal(sums.get('oak_log'), 12);
  assert.equal(sums.get('apple'), 3);
  assert.equal(sums.get('dirt'), undefined);
  assert.equal(countItems(harness.bot, ['oak_log']), 12);
  assert.equal(countItems(harness.bot, ['oak_log', 'apple']), 15);
  assert.equal(countItems(harness.bot, ['dirt']), 0);
  assert.equal(countItems(harness.bot, []), 0);
});

test('inventory skill aggregates by name, highest count first', async () => {
  const harness = createFakeBot();
  seedDuplicateStacks(harness);
  const context = makeContext(harness);
  const result = await runWithTimeout(inventorySkill.run(context.ctx, {}, context.signal), 2000, 'inventory');
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'inventory');
  assert.deepEqual(result.data?.items, [
    { name: 'oak_log', count: 12 },
    { name: 'apple', count: 3 },
  ]);
  assert.equal(result.data?.totalCount, 15);
  assert.equal(result.metrics?.totalCount, 15);
});

test('inventory skill filters by a concrete item selector', async () => {
  const harness = createFakeBot();
  seedDuplicateStacks(harness);
  const context = makeContext(harness);
  const result = await runWithTimeout(
    inventorySkill.run(context.ctx, { item: 'apple' }, context.signal),
    2000,
    'inventory apple',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.item, 'apple');
  assert.deepEqual(result.data?.items, [{ name: 'apple', count: 3 }]);
  assert.equal(result.metrics?.totalCount, 3);
});

test('inventory skill: wood group never matches planks', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'oak_log', count: 4 },
      { name: 'oak_planks', count: 9 },
      { name: 'birch_log', count: 2 },
    ],
  });
  const context = makeContext(harness);
  const wood = await runWithTimeout(
    inventorySkill.run(context.ctx, { item: 'wood' }, context.signal),
    2000,
    'inventory wood',
  );
  assert.equal(wood.ok, true, wood.reason ?? 'wood run failed');
  const woodNames = (wood.data?.items as Array<{ name: string }>).map((entry) => entry.name);
  assert.deepEqual(woodNames, ['oak_log', 'birch_log']);
  assert.equal(wood.metrics?.totalCount, 6);

  const planks = await runWithTimeout(
    inventorySkill.run(context.ctx, { item: 'planks' }, context.signal),
    2000,
    'inventory planks',
  );
  assert.equal(planks.ok, true, planks.reason ?? 'planks run failed');
  assert.deepEqual(planks.data?.items, [{ name: 'oak_planks', count: 9 }]);
});

test('inventory skill rejects an unknown selector', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 1 }] });
  const context = makeContext(harness);
  const preconditions = inventorySkill.preconditions(context.ctx, { item: 'not_an_item' });
  assert.equal(preconditions.ok, false);
  assert.match(preconditions.reasons.join(' '), /unknown item selector/);
  const result = await runWithTimeout(
    inventorySkill.run(context.ctx, { item: 'not_an_item' }, context.signal),
    2000,
    'inventory unknown',
  );
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /unknown item selector/);
});

test('inventory skill params schema and limits', () => {
  const parse = compileParams(inventorySkill.paramsSchema!);
  const empty = parse({});
  assert.equal(empty.ok, true);
  if (empty.ok) assert.equal(empty.value.item, undefined);
  assert.equal(parse({ item: 'oak_log' }).ok, true);
  assert.equal(parse({ item: 'Oak Log' }).ok, false);
  assert.equal(parse({ item: 'oak_log', extra: 1 }).ok, false);
  assert.equal(inventorySkill.interruptible, true);
  assert.equal(inventorySkill.maxRuntimeMs, 1000);
  assert.equal(inventorySkill.cleanupMs, 100);
  assert.equal(typeof inventorySkill.cancel, 'function');
});
