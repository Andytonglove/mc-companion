/**
 * mine_blocks: surface snapshot only, real tool levels, world+drop double proof
 * and Fortune block-count semantics (spec 7.8).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { mineBlocksSkill } from '../../src/skills/mining.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

async function mine(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown>) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(mineBlocksSkill.run(ctx, params as any, signal), 5000, 'mine_blocks');
}

test('mine_blocks: stone needs both the world change and the mapped drop', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const result = await mine(harness, { block: 'stone' });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'mined');
  assert.equal(data.count, 1);
  assert.equal(data.countUnit, 'blocks');
  assert.equal(data.blocks.length, 1);
  assert.deepEqual(data.drops, [{ name: 'cobblestone', count: 1 }]);
  assert.equal(harness.getBlock({ x: 2, y: 64, z: 0 }), null);
  assert.equal(harness.countItem('cobblestone'), 1);
});

test('mine_blocks: dirt can be hand-mined without equipping a tool', async () => {
  const harness = createFakeBot();
  harness.setBlock('dirt', { x: 2, y: 64, z: 0 });
  const result = await mine(harness, { block: 'dirt' });
  assert.equal(result.ok, true);
  assert.equal((result.data as any).drops[0].name, 'dirt');
  assert.equal(harness.calls.equip.length, 0);
});

test('mine_blocks: specified tool that is missing is rejected', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const { ctx } = makeContext(harness);
  const pre = mineBlocksSkill.preconditions(ctx, { block: 'stone', tool: 'iron_pickaxe' });
  assert.equal(pre.ok, false);
  assert.match(pre.reasons.join(';'), /tool_missing/);
  const result = await mine(harness, { block: 'stone', tool: 'iron_pickaxe' });
  assert.equal(result.ok, false);
  assert.equal(harness.calls.dig.length, 0);
});

test('mine_blocks: specified tool that is too weak is rejected', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  harness.setBlock('obsidian', { x: 2, y: 64, z: 0 });
  const { ctx } = makeContext(harness);
  const pre = mineBlocksSkill.preconditions(ctx, { block: 'obsidian', tool: 'wooden_pickaxe' });
  assert.equal(pre.ok, false);
  assert.match(pre.reasons.join(';'), /tool_too_weak/);
  const result = await mine(harness, { block: 'obsidian', tool: 'wooden_pickaxe' });
  assert.equal(result.ok, false);
  assert.equal(harness.calls.dig.length, 0);
});

test('mine_blocks: container/structure blocks are outside the natural whitelist', () => {
  const harness = createFakeBot();
  const { ctx } = makeContext(harness);
  for (const block of ['chest', 'spawner', 'bedrock']) {
    const pre = mineBlocksSkill.preconditions(ctx, { block });
    assert.equal(pre.ok, false, `${block} should be rejected`);
  }
});

test('mine_blocks: gravity danger above a candidate excludes it', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.setBlock('gravel', { x: 2, y: 65, z: 0 });
  const result = await mine(harness, { block: 'stone' });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_visible_candidates');
  assert.equal(harness.calls.dig.length, 0);
});

test('mine_blocks: an unknown dig error stops immediately with effectState unknown', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.script.fail.dig = new Error('dig desync');
  const result = await mine(harness, { block: 'stone' });
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /dig_error/);
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
});

test('mine_blocks: Fortune-style extra items never multiply countUnit=blocks', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'wooden_pickaxe', count: 1 },
      { name: 'cobblestone', count: 5 },
    ],
  });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  const result = await mine(harness, { block: 'stone', count: 2 });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.count, 2);
  assert.deepEqual(data.drops, [{ name: 'cobblestone', count: 2 }]);
  assert.equal(harness.countItem('cobblestone'), 7);
});

test('mine_blocks: newly exposed blocks are not re-scanned in the same run', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const originalDig = harness.bot.dig;
  harness.bot.dig = async (block: any, forceLook?: any): Promise<void> => {
    await originalDig(block, forceLook);
    // Simulate a block that becomes exposed only after the first dig.
    harness.setBlock('stone', { x: 4, y: 64, z: 0 });
  };
  const result = await mine(harness, { block: 'stone', count: 2 });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'partial_mined');
  assert.equal((result.data as any).count, 1);
  assert.equal(harness.getBlock({ x: 4, y: 64, z: 0 })?.name, 'stone');
});

test('mine_blocks: specified legal tool is equipped and re-verified', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'apple', count: 1 },
      { name: 'iron_pickaxe', count: 1 },
    ],
  });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const result = await mine(harness, { block: 'stone', tool: 'iron_pickaxe' });
  assert.equal(result.ok, true);
  assert.equal(harness.calls.equip.length, 1);
  assert.equal(harness.calls.equip[0]!.name, 'iron_pickaxe');
});

test('mine_blocks: missing candidates fail without digging', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  const result = await mine(harness, { block: 'stone' });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_visible_candidates');
  assert.equal(harness.calls.dig.length, 0);
});

test('mine_blocks: schema limits count/radius', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'wooden_pickaxe', count: 1 }] });
  const tooMany = await mine(harness, { block: 'stone', count: 65 });
  assert.equal(tooMany.ok, false);
  const tooSmall = await mine(harness, { block: 'stone', radius: 3 });
  assert.equal(tooSmall.ok, false);
});

test('mine_blocks: keeps using the equipped tool for multiple blocks', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'apple', count: 1 },
      { name: 'iron_pickaxe', count: 1 },
    ],
  });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  const result = await mine(harness, { block: 'stone', count: 2 });
  assert.equal(result.ok, true);
  assert.equal((result.data as any).count, 2);
  assert.equal(harness.calls.equip.length, 1);
});
