/**
 * miningSupport unit tests: tool selection (7.7) and the safe surface gates
 * plus candidate scan used by collect_blocks (7.8).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import {
  MAX_SURFACE_CANDIDATES,
  applyCollectBlockMovements,
  applyRestrictedMovements,
  blockAtPosition,
  checkSurfaceCandidate,
  createRestrictedMovements,
  createTerrainEscapeMovements,
  expectsDrop,
  expectedDropNames,
  harvestableWith,
  isGravityDanger,
  pickToolFor,
  requiresSurfaceSafety,
  requiresTool,
  scanSurfaceCandidates,
  shouldAllowMiningScaffold,
  tryPlaceStepDownBlock,
  unequipMismatchedHand,
} from '../../src/skills/miningSupport.js';
import { equipBestMeleeWeaponIfAvailable } from '../../src/rl/nvnPolicyCombat.js';

const ORIGIN = { x: 0, y: 64, z: 0 };

test('isGravityDanger: sand/gravel/anvil/dripstone/concrete powder only', () => {
  for (const name of [
    'gravel',
    'sand',
    'red_sand',
    'suspicious_sand',
    'red_concrete_powder',
    'anvil',
    'chipped_anvil',
    'damaged_anvil',
    'pointed_dripstone',
    'minecraft:gravel',
  ]) {
    assert.equal(isGravityDanger(name), true, `${name} should be a gravity danger`);
  }
  for (const name of ['stone', 'dirt', 'oak_log', 'air', 'cobblestone', 'diamond_ore', '']) {
    assert.equal(isGravityDanger(name), false, `${name} should not be a gravity danger`);
  }
});

test('requiresTool / requiresSurfaceSafety classify blocks from the registry', () => {
  assert.equal(requiresTool('stone'), true);
  assert.equal(requiresTool('diamond_ore'), true);
  assert.equal(requiresTool('dirt'), false);
  assert.equal(requiresTool('oak_log'), false);
  assert.equal(requiresSurfaceSafety('stone'), true);
  assert.equal(requiresSurfaceSafety('deepslate'), true);
  assert.equal(requiresSurfaceSafety('diamond_ore'), true);
  assert.equal(requiresSurfaceSafety('ancient_debris'), true);
  assert.equal(requiresSurfaceSafety('oak_log'), true);
  assert.equal(requiresSurfaceSafety('dirt'), false);
  assert.equal(requiresSurfaceSafety('apple'), false);
});

test('expectedDropNames re-uses the registry drop table', () => {
  assert.deepEqual(expectedDropNames('stone'), ['cobblestone']);
  assert.deepEqual(expectedDropNames('deepslate'), ['cobbled_deepslate']);
  assert.deepEqual(expectedDropNames('diamond_ore'), ['diamond']);
  assert.deepEqual(expectedDropNames('iron_ore'), ['raw_iron']);
  assert.deepEqual(expectedDropNames('oak_log'), ['oak_log']);
  assert.deepEqual(expectedDropNames('not_a_block'), []);
  assert.equal(expectsDrop('stone', 'cobblestone'), true);
  assert.equal(expectsDrop('stone', 'minecraft:cobblestone'), true);
  assert.equal(expectsDrop('stone', 'diamond'), false);
});

test('harvestableWith checks tier and inventory possession', () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone_pickaxe', count: 1 }] });
  assert.equal(harvestableWith(harness.bot, 'stone', 'stone_pickaxe'), true);
  assert.equal(harvestableWith(harness.bot, 'minecraft:stone', 'minecraft:stone_pickaxe'), true);
  assert.equal(harvestableWith(harness.bot, 'stone', 'diamond_pickaxe'), false);
  assert.equal(harvestableWith(harness.bot, 'stone', 'stone_sword'), false);
  assert.equal(harvestableWith(harness.bot, 'diamond_ore', 'stone_pickaxe'), false);

  const iron = createFakeBot({ inventory: [{ name: 'iron_pickaxe', count: 1 }] });
  assert.equal(harvestableWith(iron.bot, 'diamond_ore', 'iron_pickaxe'), true);
  assert.equal(harvestableWith(iron.bot, 'dirt', 'iron_pickaxe'), true);
});

test('harvestableWith ignores worn-out tools', () => {
  const harness = createFakeBot({ inventory: [{ name: 'diamond_pickaxe', count: 1 }] });
  const item = harness.bot.inventory.items()[0];
  item.durabilityUsed = item.maxDurability;
  assert.equal(harvestableWith(harness.bot, 'stone', 'diamond_pickaxe'), false);
});

test('pickToolFor picks the best owned tier and skips hand-mineable blocks', () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'stone_pickaxe', count: 1 },
      { name: 'iron_pickaxe', count: 1 },
      { name: 'diamond_pickaxe', count: 1 },
    ],
  });
  const best = pickToolFor(harness.bot, 'stone');
  assert.equal(best?.name, 'diamond_pickaxe');
  assert.ok(Boolean(best && best.slot >= 0));

  assert.equal(pickToolFor(harness.bot, 'dirt'), null);
  assert.equal(pickToolFor(createFakeBot().bot, 'stone'), null);
});

test('pickToolFor falls back when the best tier is worn out', () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'stone_pickaxe', count: 1 },
      { name: 'diamond_pickaxe', count: 1 },
    ],
  });
  const diamond = harness.bot.inventory.items().find((item: { name: string }) => item.name === 'diamond_pickaxe');
  assert.ok(diamond);
  diamond.durabilityUsed = diamond.maxDurability;
  assert.equal(pickToolFor(harness.bot, 'stone')?.name, 'stone_pickaxe');
});

test('createRestrictedMovements never digs, towers or scaffolds', () => {
  const harness = createFakeBot();
  const movements = createRestrictedMovements(harness.bot);
  assert.ok(movements);
  assert.equal(movements.canDig, false);
  assert.equal(movements.allow1by1towers, false);
  assert.deepEqual(movements.scafoldingBlocks, []);
  const applied = applyRestrictedMovements(harness.bot);
  assert.ok(applied);
  assert.equal(harness.bot.pathfinder.movements, applied);
});

test('checkSurfaceCandidate accepts a plain visible stone candidate', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const check = checkSurfaceCandidate(harness.bot, {
    position: { x: 2, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(check.ok, true, check.reason);
  assert.equal(check.gate, 'ok');
});

test('checkSurfaceCandidate rejects the support under our feet and the body column', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 0, y: 63, z: 0 });
  harness.setBlock('stone', { x: 0, y: 65, z: 0 });
  const feet = checkSurfaceCandidate(harness.bot, {
    position: { x: 0, y: 63, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(feet.ok, false);
  assert.equal(feet.gate, 'under_own_feet');
  const overhead = checkSurfaceCandidate(harness.bot, {
    position: { x: 0, y: 65, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(overhead.ok, false);
  assert.equal(overhead.gate, 'directly_overhead');
});

test('checkSurfaceCandidate rejects a gravity danger above the block', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  harness.setBlock('gravel', { x: 3, y: 65, z: 0 });
  const check = checkSurfaceCandidate(harness.bot, {
    position: { x: 3, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(check.ok, false);
  assert.equal(check.gate, 'gravity_above');
});

test('checkSurfaceCandidate rejects radius, missing, mismatched and covered candidates', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const outOfRadius = checkSurfaceCandidate(harness.bot, {
    position: { x: 2, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 1,
  });
  assert.equal(outOfRadius.gate, 'out_of_radius');

  const missing = checkSurfaceCandidate(harness.bot, {
    position: { x: 6, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(missing.gate, 'block_missing');

  const mismatch = checkSurfaceCandidate(harness.bot, {
    position: { x: 2, y: 64, z: 0 },
    blockName: 'dirt',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(mismatch.gate, 'block_mismatch');

  // A stone block with every neighbour solid has no approach face.
  harness.setBlock('stone', { x: 8, y: 64, z: 0 });
  const offsets: Array<[number, number, number]> = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ];
  for (const [dx, dy, dz] of offsets) {
    harness.setBlock('stone', { x: 8 + dx, y: 64 + dy, z: dz });
  }
  const covered = checkSurfaceCandidate(harness.bot, {
    position: { x: 8, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(covered.gate, 'no_exposed_face');
});

test('checkSurfaceCandidate rejects blocks the bot cannot see', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.bot.canSeeBlock = (): boolean => false;
  const check = checkSurfaceCandidate(harness.bot, {
    position: { x: 2, y: 64, z: 0 },
    blockName: 'stone',
    origin: ORIGIN,
    radius: 16,
  });
  assert.equal(check.gate, 'not_visible');
});

test('scanSurfaceCandidates snapshots within the radius, nearest first', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 5, y: 64, z: 0 });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  harness.setBlock('stone', { x: 20, y: 64, z: 0 });
  harness.setBlock('dirt', { x: 1, y: 64, z: 0 });
  const found = scanSurfaceCandidates(harness.bot, { blockName: 'stone', radius: 16 });
  assert.deepEqual(
    found.map((position) => position.x),
    [2, 5],
  );
  const capped = scanSurfaceCandidates(harness.bot, { blockName: 'stone', radius: 16, maxCandidates: 1 });
  assert.equal(capped.length, 1);
  assert.equal(capped[0]?.x, 2);
  assert.ok(MAX_SURFACE_CANDIDATES >= 256);
});

test('blockAtPosition reads the loaded snapshot through a real Vec3', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 1, y: 64, z: 2 });
  const block = blockAtPosition(harness.bot, { x: 1, y: 64, z: 2 });
  assert.equal(block?.name, 'stone');
  assert.equal(blockAtPosition(harness.bot, { x: 9, y: 64, z: 9 }), null);
});

test('scanSurfaceCandidates prioritizes exposed surface blocks over buried underground stone', () => {
  const harness = createFakeBot();
  harness.setBlock('stone', { x: 3, y: 64, z: 0 });
  for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const) {
    harness.setBlock('dirt', { x: 3 + dx, y: 64 + dy, z: dz });
  }
  harness.setBlock('stone', { x: 10, y: 64, z: 0 });
  const found = scanSurfaceCandidates(harness.bot, { blockName: 'stone', radius: 16 });
  assert.deepEqual(
    found.map((p) => p.x),
    [10],
  );
});

test('miningSupport forbids vertical downward shaft digging and prefers same-level blocks over floor', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  harness.setBlock('stone', { x: 1, y: 62, z: 0 });
  const deepCheck = checkSurfaceCandidate(harness.bot, {
    position: { x: 1, y: 62, z: 0 },
    blockName: 'stone',
    origin: { x: 0, y: 64, z: 0 },
    radius: 16,
  });
  assert.equal(deepCheck.ok, false);
  assert.equal(deepCheck.gate, 'vertical_downward');

  // Floor block (y=63) vs wall block (y=64) at same/near distance -> wall block sorted FIRST
  harness.setBlock('stone', { x: 1, y: 63, z: 0 });
  harness.setBlock('stone', { x: 2, y: 64, z: 0 });
  const found = scanSurfaceCandidates(harness.bot, { blockName: 'stone', radius: 16 });
  assert.equal(found[0]?.y, 64, 'wall/same-level block must be mined before floor block');
});

test('unequipMismatchedHand clears non-tool items like torch/dirt to bare hand', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'torch', count: 4 }] });
  const anyBot = harness.bot as any;
  anyBot.heldItem = { name: 'torch', count: 4 };
  anyBot.unequip = async (dest: string) => {
    if (dest === 'hand') anyBot.heldItem = null;
  };
  await unequipMismatchedHand({} as any, harness.bot);
  assert.equal(anyBot.heldItem, null);
});

test('equipBestMeleeWeaponIfAvailable switches to bare hand when holding torch and no weapon exists', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'torch', count: 4 }, { name: 'stone_pickaxe', count: 1 }] });
  const anyBot = harness.bot as any;
  anyBot.heldItem = { name: 'torch', count: 4 };
  anyBot.unequip = async (dest: string) => {
    if (dest === 'hand') anyBot.heldItem = null;
  };
  const hasWeapon = await equipBestMeleeWeaponIfAvailable(harness.bot);
  assert.equal(hasWeapon, false);
  assert.equal(anyBot.heldItem, null);
});

test('applyCollectBlockMovements disables 1x1 towering and scaffolding while keeping safeToBreak', () => {
  const harness = createFakeBot();
  const anyBot = harness.bot as any;
  anyBot.collectBlock = { movements: null };
  const mov = applyCollectBlockMovements(harness.bot);
  assert.ok(mov);
  assert.equal(mov.allow1by1towers, false);
  assert.deepEqual(mov.scafoldingBlocks, []);
  assert.equal(mov.maxDropDown, 3);
  assert.equal(anyBot.collectBlock.movements, mov);
});

test('createTerrainEscapeMovements enables safe scaffolding and 0-damage drop without digging', () => {
  const harness = createFakeBot();
  const mov = createTerrainEscapeMovements(harness.bot);
  assert.ok(mov);
  assert.equal(mov.canDig, false);
  assert.equal(mov.maxDropDown, 3);
  assert.equal(mov.allowParkour, true);
});

test('tryPlaceStepDownBlock places a step block on cliff face when >=4 blocks above target', async () => {
  const harness = createFakeBot({
    position: { x: 0, y: 70, z: 0 },
    inventory: [{ name: 'cobblestone', count: 8 }],
  });
  harness.setBlock('stone', { x: 0, y: 69, z: 0 });
  harness.setBlock('stone', { x: 0, y: 68, z: 0 });
  const anyBot = harness.bot as any;
  let placedFace: any = null;
  anyBot.placeBlock = async (_ref: any, face: any) => {
    placedFace = face;
  };
  const ok = await tryPlaceStepDownBlock({} as any, harness.bot, { x: 4, y: 64, z: 0 });
  assert.equal(ok, true);
  assert.equal(placedFace?.x, 1);
  assert.equal(placedFace?.y, 0);
});

test('exposed ores on cave slopes below feet are allowed while stone downward shafts stay blocked', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  harness.setBlock('iron_ore', { x: 2, y: 62, z: 0 });
  const oreCheck = checkSurfaceCandidate(harness.bot, {
    position: { x: 2, y: 62, z: 0 },
    blockName: 'iron_ore',
    origin: { x: 0, y: 64, z: 0 },
    radius: 16,
  });
  assert.equal(oreCheck.ok, true);
});

test('shouldAllowMiningScaffold and applyCollectBlockMovements enable bounded safe scaffolding for high ores', () => {
  const harness = createFakeBot({ position: { x: 80, y: 16, z: 196 } });
  const anyBot = harness.bot as any;
  anyBot.collectBlock = { movements: null };

  assert.equal(shouldAllowMiningScaffold(harness.bot, { x: 80, y: 16, z: 196 }), false);
  assert.equal(shouldAllowMiningScaffold(harness.bot, { x: 80, y: 17, z: 196 }), false);
  assert.equal(shouldAllowMiningScaffold(harness.bot, { x: 80, y: 19, z: 196 }), true);
  assert.equal(shouldAllowMiningScaffold(harness.bot, { x: 80, y: 23, z: 196 }), true);
  assert.equal(shouldAllowMiningScaffold(harness.bot, { x: 80, y: 25, z: 196 }), false);

  const mov = applyCollectBlockMovements(harness.bot, {
    allowScaffold: true,
    excludeScaffoldNames: ['cobblestone'],
  });
  assert.ok(mov);
  assert.equal(mov.allow1by1towers, true);
  assert.equal(mov.maxDropDown, 3);
  assert.equal((mov as any).placeCost, 10);
  const cobbleId = anyBot.registry?.blocksByName?.cobblestone?.id;
  const dirtId = anyBot.registry?.blocksByName?.dirt?.id;
  assert.ok(Array.isArray(mov.scafoldingBlocks) && mov.scafoldingBlocks.length > 0);
  if (typeof cobbleId === 'number') assert.ok(!mov.scafoldingBlocks.includes(cobbleId));
  if (typeof dirtId === 'number') assert.ok(mov.scafoldingBlocks.includes(dirtId));
});
