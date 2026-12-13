/**
 * collect_blocks / pickup_items contract tests (spec 7.1/7.2/7.8).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { collectBlocksSkill, pickupItemsSkill, type CollectParams } from '../../src/skills/collect.js';
import { compileParams } from '../../src/skills/params.js';
import { delay, isAbortError, makeContext, runWithTimeout } from './skillCtx.js';

function collectParams(overrides: Partial<CollectParams> = {}): CollectParams {
  return { block: 'stone', count: 1, radius: 32, ...overrides };
}

test('collect_blocks: success only when the drop entered the inventory', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams(), context.signal),
    5000,
    'collect one block',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'collect');
  assert.equal(result.data?.requested, 1);
  assert.equal(result.data?.collected, 1);
  assert.equal(result.metrics?.collected, 1);
  assert.equal(harness.countItem('cobblestone'), 1, 'the drop must be in the inventory');
  assert.equal(harness.getBlock({ x: 3, y: 64, z: 0 }), null, 'the world block must be gone');
  assert.ok(context.labels.includes('dig'), 'near target must use native dig');
  assert.equal(harness.bot.heldItem?.name, 'stone_pickaxe', 'the required pickaxe must be in hand');
});

test('collect_blocks: equips the required tool when it is not held yet', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  // The fake starts with the first inventory item in hand; force the tool to be
  // inventory-only so the equip step is actually exercised.
  harness.bot.heldItem = null;
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    5000,
    'collect equip tool',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.ok(context.labels.includes('equip'));
  assert.ok(
    harness.calls.equip.some((call) => call.name === 'stone_pickaxe' && call.destination === 'hand'),
    'the pickaxe must be equipped before digging',
  );
  assert.equal(result.metrics?.collected, 1);
});

test('collect_blocks: a dig without a confirmed drop is not success', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.script.produceDrops = false;
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams(), context.signal),
    5000,
    'collect no drop',
  );
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'drop_not_confirmed');
  assert.equal(result.metrics?.collected, 0);
  assert.equal(result.data?.collected, 0);
  assert.equal(harness.countItem('cobblestone'), 0);
  assert.equal(harness.getBlock({ x: 3, y: 64, z: 0 }), null, 'the dig itself happened');
});

test('collect_blocks: exhausted partial returns the exact recoverable shape', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ count: 3 }), context.signal),
    5000,
    'collect partial',
  );
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'partial');
  assert.equal(result.effectState, 'known');
  assert.equal(result.retrySafe, true);
  assert.deepEqual(result.metrics, { collected: 1, requested: 3 });
  assert.deepEqual(result.data, { kind: 'collect', block: 'stone', requested: 3, collected: 1 });
  assert.equal(harness.countItem('cobblestone'), 1);
});

test('collect_blocks: never retries the same coordinate', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.script.produceDrops = false;
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  harness.setBlock('stone', { x: 3, y: 64, z: 3 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ count: 2, radius: 16 }), context.signal),
    6000,
    'collect no retry',
  );
  assert.equal(result.ok, false);
  assert.equal(result.metrics?.collected, 0);
  const digOps = harness.rawOps.filter((operation) => operation.op === 'dig');
  assert.equal(digOps.length, 2, 'each coordinate is dug at most once');
  assert.equal(harness.calls.dig.length, 2);
  const coordinates = new Set(harness.calls.dig.map((position) => `${position.x},${position.y},${position.z}`));
  assert.equal(coordinates.size, 2, 'the same failing coordinate must not be retried');
});

test('collect_blocks: an unknown dig error stops with effectState unknown', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.script.fail.dig = new Error('network exploded');
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  harness.setBlock('stone', { x: 5, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 16 }), context.signal),
    5000,
    'collect dig error',
  );
  assert.equal(result.ok, false);
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
  assert.match(result.reason ?? '', /dig_error/);
  assert.equal(result.data?.collected, 0);
  const digOps = harness.rawOps.filter((operation) => operation.op === 'dig');
  assert.equal(digOps.length, 1, 'a second block must not be swapped in to hide the error');
});

test('collect_blocks: pure pathfind timeout on intact block skips candidate and succeeds on next', async () => {
  const harness = createFakeBot();
  harness.setBlock('oak_log', { x: 6, y: 64, z: 0 });
  harness.setBlock('oak_log', { x: 8, y: 64, z: 0 });
  const originalCollect = harness.bot.collectBlock.collect.bind(harness.bot.collectBlock);
  let calls = 0;
  harness.bot.collectBlock.collect = async (target: any): Promise<void> => {
    calls += 1;
    if (calls === 1) {
      throw new Error('Took to long to decide path to goal!');
    }
    return originalCollect(target);
  };
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ block: 'oak_log', count: 1, radius: 16 }), context.signal),
    5000,
    'collect skip path timeout',
  );
  assert.equal(result.ok, true, result.reason ?? 'should recover on next tree');
  assert.equal(result.metrics?.collected, 1);
  assert.equal(calls, 2);
});

test('collect_blocks: gravity danger above a candidate makes it skip', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  harness.setBlock('gravel', { x: 3, y: 65, z: 0 });
  harness.setBlock('stone', { x: 3, y: 64, z: 3 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 16 }), context.signal),
    5000,
    'collect gravity gate',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.metrics?.collected, 1);
  assert.equal(harness.getBlock({ x: 3, y: 64, z: 0 })?.name, 'stone', 'unsafe candidate must stay untouched');
  assert.ok(harness.calls.dig.every((position) => !(position.x === 3 && position.z === 0)));
});

test('collect_blocks: a block directly overhead is skipped', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 0, y: 65, z: 0 });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    5000,
    'collect roof gate',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.metrics?.collected, 1);
  assert.equal(harness.getBlock({ x: 0, y: 65, z: 0 })?.name, 'stone');
  assert.ok(harness.calls.dig.every((position) => position.y !== 65));
});

test('collect_blocks: the support under our feet is skipped', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 0, y: 63, z: 0 });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    5000,
    'collect feet gate',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.metrics?.collected, 1);
  assert.equal(harness.getBlock({ x: 0, y: 63, z: 0 })?.name, 'stone');
});

test('collect_blocks: radius is respected', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 20, y: 64, z: 0 });
  const context = makeContext(harness);
  const outside = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    3000,
    'collect radius outer',
  );
  assert.equal(outside.ok, false);
  assert.match(outside.reason ?? '', /no_visible_block/);
  assert.equal(harness.getBlock({ x: 20, y: 64, z: 0 })?.name, 'stone');
  assert.equal(harness.calls.dig.length, 0);

  harness.setBlock('stone', { x: 6, y: 64, z: 0 });
  const inside = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    5000,
    'collect radius inner',
  );
  assert.equal(inside.ok, true, inside.reason ?? 'run failed');
  assert.equal(inside.metrics?.collected, 1);
  assert.equal(harness.getBlock({ x: 20, y: 64, z: 0 })?.name, 'stone');
});

test('collect_blocks: missing tool fails clearly and never digs bare-handed', async () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    3000,
    'collect missing tool',
  );
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'missing_tool');
  assert.equal(harness.calls.dig.length, 0);
  assert.equal(harness.getBlock({ x: 2, y: 64, z: 0 })?.name, 'stone');
});

test('collect_blocks: a near target uses native dig instead of collectblock', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const seen: unknown[] = [];
  const original = harness.bot.collectBlock.collect.bind(harness.bot.collectBlock);
  harness.bot.collectBlock.collect = (target: unknown): Promise<void> => {
    seen.push(target);
    return original(target);
  };
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 8 }), context.signal),
    5000,
    'collect near',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(seen.length, 0);
  assert.ok(context.labels.includes('dig'));
  assert.ok(!context.labels.includes('collectBlock.collect'));
});

test('collect_blocks: a far target uses collectblock', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 8, y: 64, z: 0 });
  const seen: unknown[] = [];
  const original = harness.bot.collectBlock.collect.bind(harness.bot.collectBlock);
  harness.bot.collectBlock.collect = (target: unknown): Promise<void> => {
    seen.push(target);
    return original(target);
  };
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ radius: 16 }), context.signal),
    5000,
    'collect far',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(seen.length, 1);
  assert.ok(context.labels.includes('collectBlock.collect'));
  assert.equal(result.metrics?.collected, 1);
});

test('collect_blocks: a full inventory is rejected up front', async () => {
  const harness = createFakeBot({
    inventory: Array.from({ length: 45 }, () => ({ name: 'cobblestone', count: 64 })),
  });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const context = makeContext(harness);
  const preconditions = collectBlocksSkill.preconditions(context.ctx, collectParams());
  assert.equal(preconditions.ok, false);
  assert.match(preconditions.reasons.join(' '), /inventory is full/);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams(), context.signal),
    3000,
    'collect full inventory',
  );
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'inventory_full');
  assert.equal(harness.calls.dig.length, 0);
});

test('collect_blocks: cancel stops collectblock without reporting completion', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.script.digMs = 120;
  harness.setBlock('stone', { x: 8, y: 64, z: 0 });
  let cancellations = 0;
  const originalCancel = harness.bot.collectBlock.cancelTask.bind(harness.bot.collectBlock);
  harness.bot.collectBlock.cancelTask = (): void => {
    cancellations += 1;
    originalCancel();
  };
  const context = makeContext(harness);
  const running = collectBlocksSkill.run(context.ctx, collectParams({ radius: 16 }), context.signal);
  await delay(40);
  collectBlocksSkill.cancel?.(context.ctx, collectParams({ radius: 16 }), 'host stop');
  context.controller.abort(new Error('host stop'));
  await assert.rejects(runWithTimeout(running, 6000, 'collect cancel'), (error: unknown) => isAbortError(error));
  assert.equal(cancellations, 1);
  assert.equal(harness.calls.setGoal.at(-1), null);
});

test('collect_blocks: unknown block names and params are rejected', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  assert.match(
    collectBlocksSkill.preconditions(context.ctx, { block: 'not_a_block' }).reasons.join(' '),
    /unknown block/,
  );
  assert.match(
    collectBlocksSkill.preconditions(context.ctx, {} as Partial<CollectParams>).reasons.join(' '),
    /block is required/,
  );
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ block: 'not_a_block' }), context.signal),
    2000,
    'collect unknown block',
  );
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /unknown_block/);
});

test('collect_blocks: defaults, limits and definition match the spec table', () => {
  const parse = compileParams(collectBlocksSkill.paramsSchema!);
  const withBlock = parse({ block: 'stone' });
  assert.equal(withBlock.ok, true);
  if (withBlock.ok) {
    assert.equal(withBlock.value.count, 1);
    assert.equal(withBlock.value.radius, 32);
  }
  assert.equal(parse({}).ok, false);
  assert.equal(parse({ block: 'stone', count: 0 }).ok, false);
  assert.equal(parse({ block: 'stone', count: 257 }).ok, false);
  assert.equal(parse({ block: 'stone', radius: 3 }).ok, false);
  assert.equal(parse({ block: 'stone', radius: 129 }).ok, false);
  assert.equal(parse({ block: 'stone', extra: true }).ok, false);
  assert.equal(collectBlocksSkill.interruptible, true);
  assert.equal(collectBlocksSkill.maxRuntimeMs, 600000);
  assert.equal(collectBlocksSkill.cleanupMs, 2500);
  assert.equal(typeof collectBlocksSkill.cancel, 'function');
});

test('collect_blocks: distant surface logs are not skipped by current-eye canSeeBlock and return data.block', async () => {
  const harness = createFakeBot();
  harness.setBlock('oak_log', { x: 12, y: 64, z: 0 });
  harness.bot.canSeeBlock = (): boolean => false;
  const context = makeContext(harness);
  const result = await runWithTimeout(
    collectBlocksSkill.run(context.ctx, collectParams({ block: 'oak_log', count: 1, radius: 16 }), context.signal),
    5000,
    'collect distant log',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'collect');
  assert.equal(result.data?.block, 'oak_log');
  assert.equal(result.data?.collected, 1);
});

test('collect_blocks: equips best axe for logs and switches off pickaxe to bare hand when no axe is owned', async () => {
  const withAxe = createFakeBot({
    inventory: [
      { name: 'wooden_pickaxe', count: 1 },
      { name: 'iron_axe', count: 1 },
    ],
  });
  withAxe.setBlock('oak_log', { x: 2, y: 64, z: 0 });
  const ctxAxe = makeContext(withAxe);
  const resAxe = await runWithTimeout(
    collectBlocksSkill.run(ctxAxe.ctx, collectParams({ block: 'oak_log', count: 1, radius: 8 }), ctxAxe.signal),
    5000,
    'collect log with axe',
  );
  assert.equal(resAxe.ok, true, resAxe.reason ?? 'run failed');
  assert.equal(withAxe.bot.heldItem?.name, 'iron_axe');

  const noAxe = createFakeBot({
    inventory: [{ name: 'wooden_pickaxe', count: 1 }],
  });
  await noAxe.bot.equip(noAxe.bot.inventory.items()[0], 'hand');
  assert.equal(noAxe.bot.heldItem?.name, 'wooden_pickaxe');
  noAxe.setBlock('oak_log', { x: 2, y: 64, z: 0 });
  const ctxBare = makeContext(noAxe);
  const resBare = await runWithTimeout(
    collectBlocksSkill.run(ctxBare.ctx, collectParams({ block: 'oak_log', count: 1, radius: 8 }), ctxBare.signal),
    5000,
    'collect log bare hand',
  );
  assert.equal(resBare.ok, true, resBare.reason ?? 'run failed');
  assert.equal(noAxe.bot.heldItem, null, 'must unequip mismatched pickaxe to chop bare-handed');
});

// ---------------------------------------------------------------------------
// pickup_items
// ---------------------------------------------------------------------------

test('pickup_items: reports approached navigation attempts, not pickups', async () => {
  const harness = createFakeBot();
  const first = harness.spawnEntity({
    name: 'item',
    type: 'object',
    item: 'cobblestone',
    position: { x: 2, y: 64, z: 0 },
  });
  harness.spawnEntity({
    name: 'item',
    type: 'object',
    item: 'cobblestone',
    position: { x: 4, y: 64, z: 0 },
  });
  const context = makeContext(harness);
  const running = pickupItemsSkill.run(context.ctx, { seconds: 1 }, context.signal);
  setTimeout(() => harness.removeEntity(first.id), 300);
  const result = await runWithTimeout(running, 5000, 'pickup window');
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'pickup_finished');
  assert.equal(result.data?.approached, 2);
  assert.equal(result.metrics?.approached, 2);
  assert.equal(harness.countItem('cobblestone'), 0, 'approaching is not picking up');
  assert.ok(harness.calls.setGoal.includes('GoalNear'));
  assert.equal(harness.calls.setGoal.at(-1), null);
});

test('pickup_items: an empty ground still completes on the timer', async () => {
  const harness = createFakeBot();
  const context = makeContext(harness);
  const result = await runWithTimeout(
    pickupItemsSkill.run(context.ctx, { seconds: 1 }, context.signal),
    5000,
    'pickup empty',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.kind, 'pickup_finished');
  assert.equal(result.data?.approached, 0);
  assert.equal(result.metrics?.approached, 0);
});

test('pickup_items: defaults, limits and definition match the spec table', () => {
  const parse = compileParams(pickupItemsSkill.paramsSchema!);
  const defaults = parse({});
  assert.equal(defaults.ok, true);
  if (defaults.ok) assert.equal(defaults.value.seconds, 20);
  assert.equal(parse({ seconds: 0 }).ok, false);
  assert.equal(parse({ seconds: 121 }).ok, false);
  assert.equal(parse({ seconds: 1, extra: 1 }).ok, false);
  assert.equal(pickupItemsSkill.interruptible, true);
  assert.equal(pickupItemsSkill.maxRuntimeMs, 120000);
  assert.equal(pickupItemsSkill.cleanupMs, 150);
  assert.equal(typeof pickupItemsSkill.cancel, 'function');
});

test('pickup_items: skips a stalled unreachable drop and moves on to the next reachable drop', async () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  // Closer drop (2.6m) stays unreachable; second drop (4.5m) is reached & removed after skip.
  harness.spawnEntity({
    name: 'item',
    type: 'object',
    item: 'bone',
    position: { x: 2.6, y: 66, z: 0 },
  });
  const second = harness.spawnEntity({
    name: 'item',
    type: 'object',
    item: 'iron_ingot',
    position: { x: 4.5, y: 64, z: 0 },
  });
  // Simulate pathfinder picking up the second drop once its GoalNear is targeted.
  let goalsSet = 0;
  const origSetGoal = harness.bot.pathfinder.setGoal.bind(harness.bot.pathfinder);
  harness.bot.pathfinder.setGoal = (goal: any) => {
    origSetGoal(goal);
    if (goal) {
      goalsSet += 1;
      if (goalsSet === 2) {
        harness.addItem('iron_ingot', 1);
        harness.removeEntity(second.id);
      }
    }
  };
  const context = makeContext(harness);
  const result = await runWithTimeout(
    pickupItemsSkill.run(context.ctx, { seconds: 6 }, context.signal),
    8000,
    'pickup skip stalled',
  );
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(result.data?.approached, 2, 'must skip stalled first item and approach second');
  assert.equal(result.data?.skipped, 1);
  assert.equal(result.data?.pickedUp, 1);
});
