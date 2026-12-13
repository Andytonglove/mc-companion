import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import {
  DEFAULT_MC_VERSION,
  ITEM_GROUPS,
  canonicalBlockName,
  canonicalItemName,
  getActiveMcVersion,
  registry,
  setActiveMcVersion,
} from '../../src/skills/params.js';
import { patchDiggingMaterials } from '../../src/plugins.js';

const require = createRequire(import.meta.url);

test('multi-version registry switches cleanly across 1.21.6, 1.21.11 and 26.1', () => {
  const prev = getActiveMcVersion();
  try {
    // 1.21.6 baseline: no copper tools/chest yet
    setActiveMcVersion('1.21.6');
    assert.equal(getActiveMcVersion(), '1.21.6');
    assert.equal(canonicalItemName('copper_pickaxe'), null);
    assert.equal(canonicalBlockName('copper_chest'), null);
    assert.ok(!(ITEM_GROUPS.pickaxes ?? []).includes('copper_pickaxe'));

    // 1.21.11: copper tools, armor, and copper_chest dynamically appear
    setActiveMcVersion('1.21.11');
    assert.equal(getActiveMcVersion(), '1.21.11');
    assert.equal(canonicalItemName('copper_pickaxe'), 'copper_pickaxe');
    assert.equal(canonicalBlockName('copper_chest'), 'copper_chest');
    assert.ok((ITEM_GROUPS.pickaxes ?? []).includes('copper_pickaxe'));
    assert.ok((ITEM_GROUPS.armor ?? []).includes('copper_chestplate'));
    assert.ok(registry.blocksByName.copper_chest != null);

    // 26.1: newest Mineflayer-supported release + golden_dandelion + digging material patch
    setActiveMcVersion('26.1');
    assert.equal(getActiveMcVersion(), '26.1');
    assert.equal(canonicalItemName('golden_dandelion'), 'golden_dandelion');
    assert.ok((ITEM_GROUPS.pickaxes ?? []).includes('copper_pickaxe'));

    const mc26 = require('minecraft-data')('26.1');
    const Block26 = require('prismarine-block')('26.1');
    patchDiggingMaterials(mc26);
    const ironOre26 = new Block26(mc26.blocksByName.iron_ore.id, 0, 0);
    const ironPick26 = mc26.itemsByName.iron_pickaxe.id;
    assert.equal(ironOre26.digTime(ironPick26, false, false, false, [], {}), 750);

    // Unsupported version fails loudly without corrupting active version
    assert.throws(() => setActiveMcVersion('99.99.99'), /unsupported Minecraft version/);
    assert.equal(getActiveMcVersion(), '26.1');
  } finally {
    setActiveMcVersion(prev || DEFAULT_MC_VERSION);
  }
});
