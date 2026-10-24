/**
 * build_shelter: exact HUT_5X5 geometry, 68-block double proof, roof ordering
 * and partial-build reporting (spec 7.9).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { buildShelterSkill } from '../../src/skills/building.js';
import {
  HUT_5X5,
  canReachCell,
  footprintClearance,
  hutBlocks,
  hutDoorway,
  hutInterior,
  hutWindows,
  roofPlacementOrder,
  verifyHut,
  worldCountsComplete,
} from '../../src/skills/blueprints.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

function plateau(harness: ReturnType<typeof createFakeBot>): void {
  harness.fill('stone', { x: -20, y: 63, z: -20 }, { x: 20, y: 63, z: 20 });
  harness.fill('air', { x: -20, y: 64, z: -20 }, { x: 20, y: 68, z: 20 });
}

function flatSite(harness: ReturnType<typeof createFakeBot>, origin: { x: number; y: number; z: number }): void {
  harness.fill(
    'stone',
    { x: origin.x, y: origin.y - 1, z: origin.z },
    { x: origin.x + 4, y: origin.y - 1, z: origin.z + 4 },
  );
  harness.fill(
    'air',
    { x: origin.x - 1, y: origin.y, z: origin.z - 1 },
    { x: origin.x + 5, y: origin.y + 3, z: origin.z + 5 },
  );
}

/**
 * The fake consumes placement from inventory *slots* only, while real
 * mineflayer consumes the held stack. This wrapper reproduces the real
 * semantics (held count decreases) so the skill's double proof can be tested
 * for all 68 cells.
 */
function realisticPlacement(harness: ReturnType<typeof createFakeBot>, failRoof = false): void {
  harness.bot.placeBlock = async (referenceBlock: any, faceVector: any): Promise<void> => {
    const target = referenceBlock.position.plus(faceVector);
    if (failRoof && target.y === 67) throw new Error('roof support failed');
    const held = harness.bot.entity.equipment[0];
    if (!held) throw new Error('no item in hand');
    const name = held.name;
    harness.setBlock(name, target);
    held.count -= 1;
    if (held.count <= 0) harness.bot.entity.equipment[0] = null;
    harness.bot.heldItem = harness.bot.entity.equipment[0] ?? null;
    harness.emit('blockUpdate', target, harness.getBlock(target));
  };
}

async function build(harness: ReturnType<typeof createFakeBot>, params: Record<string, unknown> = {}, ms = 20000) {
  const { ctx, signal } = makeContext(harness);
  return runWithTimeout(buildShelterSkill.run(ctx, params as any, signal), ms, 'build_shelter');
}

test('blueprints: HUT_5X5 is 68 blocks (43 walls + 25 roof) with exact openings', () => {
  const walls = HUT_5X5.blocks.filter((block) => block.kind === 'wall');
  const roof = HUT_5X5.blocks.filter((block) => block.kind === 'roof');
  assert.equal(HUT_5X5.blocks.length, 68);
  assert.equal(walls.length, 43);
  assert.equal(roof.length, 25);
  assert.deepEqual(HUT_5X5.expected, {
    total: 68,
    roof: 25,
    base: 25,
    interiorAir: 27,
    doorway: 2,
    windows: 3,
  });
  const origin = { x: 0, y: 0, z: 0 };
  assert.equal(hutInterior(origin).length, 27);
  assert.equal(hutDoorway(origin).length, 2);
  assert.equal(hutWindows(origin).length, 3);
  const doorwayKeys = new Set(hutDoorway(origin).map((position) => `${position.x},${position.y},${position.z}`));
  const windowKeys = new Set(hutWindows(origin).map((position) => `${position.x},${position.y},${position.z}`));
  for (const block of hutBlocks(origin)) {
    assert.equal(doorwayKeys.has(`${block.x},${block.y},${block.z}`), false);
    assert.equal(windowKeys.has(`${block.x},${block.y},${block.z}`), false);
  }
});

test('blueprints: roof order goes from the outer ring towards the centre', () => {
  const order = roofPlacementOrder({ x: 0, y: 0, z: 0 });
  assert.equal(order.length, 25);
  const ring = (block: { x: number; z: number }): number => Math.max(Math.abs(block.x - 2), Math.abs(block.z - 2));
  assert.ok(order.slice(0, 16).every((block) => ring(block) === 2));
  assert.ok(order.slice(16, 24).every((block) => ring(block) === 1));
  assert.equal(ring(order[24]!), 0);
});

test('blueprints: footprintClearance uses the whole footprint minimum', () => {
  assert.equal(footprintClearance({ x: 2, y: 64, z: 8 }, { x: 2, y: 64, z: 0 }), 8);
  assert.equal(footprintClearance({ x: 2, y: 64, z: 0 }, { x: 2, y: 64, z: 0 }), 0);
  assert.ok(footprintClearance({ x: 10, y: 64, z: 0 }, { x: 2, y: 64, z: 0 }) === 8);
});

test('blueprints: reach model tolerates foot offsets and rejects impossible cells', () => {
  assert.equal(canReachCell({ x: 1, y: 64, z: 1 }, { x: 2, y: 67, z: 2 }), true);
  assert.equal(canReachCell({ x: 0.2, y: 64.02, z: 0.5 }, { x: 0, y: 64, z: 1 }), true);
  assert.equal(canReachCell({ x: -1, y: 64, z: -1 }, { x: 4, y: 67, z: 4 }), false);
});

test('blueprints: verifyHut counts a complete structure and rejects a wall-only one', () => {
  const harness = createFakeBot();
  const origin = { x: 10, y: 64, z: 10 };
  for (let z = 0; z < 5; z++) {
    for (let x = 0; x < 5; x++) {
      harness.setBlock('stone', { x: origin.x + x, y: origin.y - 1, z: origin.z + z });
    }
  }
  for (const position of [...hutInterior(origin), ...hutDoorway(origin), ...hutWindows(origin)]) {
    harness.setBlock('air', position);
  }
  for (const block of hutBlocks(origin).filter((entry) => entry.kind === 'wall')) {
    harness.setBlock('oak_planks', block);
  }
  const wallOnly = verifyHut((position) => harness.getBlock(position), origin, 'oak_planks');
  assert.equal(wallOnly.total, 43);
  assert.equal(wallOnly.roof, 0);
  assert.equal(worldCountsComplete(wallOnly), false);
  for (const block of hutBlocks(origin).filter((entry) => entry.kind === 'roof')) {
    harness.setBlock('oak_planks', block);
  }
  const complete = verifyHut((position) => harness.getBlock(position), origin, 'oak_planks');
  assert.deepEqual(complete, HUT_5X5.expected);
  assert.equal(worldCountsComplete(complete), true);
});

test('build_shelter: insufficient material fails before any placement', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 67 }] });
  plateau(harness);
  const result = await build(harness);
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /insufficient_material/);
  assert.equal(harness.calls.place.length, 0);
  assert.equal(harness.calls.goto.length, 0);
});

test('build_shelter: builds exactly 68 blocks and verifies base/interior/doorway/windows', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 69 }] });
  plateau(harness);
  realisticPlacement(harness);
  const result = await build(harness);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'built');
  assert.equal(data.complete, true);
  assert.deepEqual(data.worldCounts, HUT_5X5.expected);
  assert.equal(data.placed, 68);
  assert.ok(data.origin);
  assert.ok(data.clearance >= 8);
  assert.equal(harness.calls.goto.length >= 68, true);
  assert.equal(data.attempted, 68);
  const leftover = harness.countItem('oak_planks') + (harness.bot.heldItem?.name === 'oak_planks' ? harness.bot.heldItem.count : 0);
  assert.equal(leftover, 1);
});

test('build_shelter: a missing roof fails as build_partial with exact worldCounts', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 69 }] });
  plateau(harness);
  realisticPlacement(harness, true);
  const result = await build(harness);
  assert.equal(result.ok, false);
  const data = result.data as any;
  assert.equal(data.kind, 'build_partial');
  assert.equal(data.complete, false);
  assert.equal(data.worldCounts.total, 43);
  assert.equal(data.worldCounts.roof, 0);
  assert.equal(data.worldCounts.base, 25);
  assert.equal(data.worldCounts.interiorAir, 27);
  assert.equal(data.worldCounts.doorway, 2);
  assert.equal(data.worldCounts.windows, 3);
  assert.equal(data.effectState, 'unknown');
  assert.equal(data.retrySafe, false);
  assert.equal(data.uncertain, 1);
});

test('build_shelter: an entity inside a footprint rejects the site', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 69 }] });
  // Only (2,64,8) has a valid footprint, so a blocker there removes it.
  flatSite(harness, { x: 2, y: 64, z: 8 });
  harness.spawnEntity({ name: 'zombie', position: { x: 4, y: 64, z: 10 } });
  const result = await build(harness);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_safe_build_site');
  assert.equal(harness.calls.place.length, 0);
});

test('build_shelter: material must be one of the four allowed types', () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_planks', count: 69 }] });
  const { ctx } = makeContext(harness);
  const pre = buildShelterSkill.preconditions(ctx, { material: 'dirt' } as any);
  assert.equal(pre.ok, false);
});
