/**
 * place_block: existing-table no-op, world+inventory double proof, safety and
 * conservative native-timeout handling (spec 7.5).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { placeBlockSkill } from '../../src/skills/placement.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

function platform(harness: ReturnType<typeof createFakeBot>, cx = 0, cz = 0): void {
  harness.fill('stone', { x: cx - 7, y: 63, z: cz - 7 }, { x: cx + 7, y: 63, z: cz + 7 });
  harness.fill('air', { x: cx - 7, y: 64, z: cz - 7 }, { x: cx + 7, y: 66, z: cz + 7 });
}

async function place(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown> = {}) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(placeBlockSkill.run(ctx, params as any, signal), 10000, 'place_block');
}

test('place_block: existing nearby table succeeds with created=false and count 0', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'crafting_table', count: 1 }] });
  platform(harness);
  harness.setBlock('crafting_table', { x: 2, y: 64, z: 1 });
  const result = await place(harness);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'placed');
  assert.equal(data.created, false);
  assert.equal(data.count, 0);
  assert.deepEqual(data.position, { x: 2, y: 64, z: 1 });
  assert.equal(harness.calls.place.length, 0);
  assert.equal(harness.countItem('crafting_table'), 1);
});

test('place_block: new table needs both the world block and the inventory decrease', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'crafting_table', count: 1 }] });
  platform(harness);
  const result = await place(harness);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.created, true);
  assert.equal(data.count, 1);
  assert.ok(data.position);
  assert.equal(harness.getBlock(data.position)?.name, 'crafting_table');
  assert.equal(harness.countItem('crafting_table'), 0);
  assert.equal(harness.calls.place.length, 1);
});

test('place_block: crafts the table item from planks when missing', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 4 }] });
  platform(harness);
  const result = await place(harness);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.created, true);
  assert.ok(harness.calls.craft.some((entry) => entry.name === 'crafting_table'));
  assert.equal(harness.countItem('oak_planks'), 0);
  assert.equal(harness.getBlock(data.position)?.name, 'crafting_table');
});

test('place_block: no safe empty target fails without sending a placement', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'crafting_table', count: 1 }] });
  // Only the block under the reference point is solid, so every candidate is
  // either occupied by the host or unsupported.
  harness.setBlock('stone', { x: 2, y: 63, z: 0 });
  harness.fill('air', { x: -3, y: 64, z: -3 }, { x: 7, y: 65, z: 3 });
  const result = await place(harness);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_safe_placement_target');
  assert.equal(harness.calls.place.length, 0);
});

test('place_block: missing material is reported before any native placement', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 3 }] });
  platform(harness);
  const result = await place(harness);
  assert.equal(result.ok, false);
  assert.equal(harness.calls.place.length, 0);
  assert.equal(harness.calls.equip.length, 0);
});

test('place_block: near=bot uses the bot as the reference point', async () => {
  const harness = createFakeBot({
    inventory: [{ name: 'crafting_table', count: 1 }],
    hostPosition: { x: 100, y: 64, z: 100 },
    position: { x: -4, y: 64, z: 3 },
  });
  platform(harness, -4, 3);
  const result = await place(harness, { near: 'bot', distance: 2 });
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.created, true);
  const dx = data.position.x + 0.5 - harness.bot.entity.position.x;
  const dz = data.position.z + 0.5 - harness.bot.entity.position.z;
  assert.ok(Math.hypot(dx, dz) <= 2.0);
});

test('place_block: native placement failure leaves an unknown, non-retryable effect', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'crafting_table', count: 1 }] });
  platform(harness);
  harness.script.fail.place = new Error('server did not answer placement');
  const result = await place(harness);
  assert.equal(result.ok, false);
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
  assert.ok(harness.rawOps.some((entry) => entry.op === 'place'));
  assert.equal((result.data as any).created, false);
});

test('place_block: distance outside 1..6 is rejected by the schema', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'crafting_table', count: 1 }] });
  platform(harness);
  const { ctx, signal } = makeContext(harness);
  const result = await placeBlockSkill.run(ctx, { distance: 7 } as any, signal);
  assert.equal(result.ok, false);
  assert.equal(harness.calls.place.length, 0);
});
