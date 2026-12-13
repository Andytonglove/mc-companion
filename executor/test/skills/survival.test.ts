import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Vec3 } from 'vec3';
import {
  chestSkill,
  placeTorchSkill,
  shareSupplySkill,
  sleepSkill,
  smeltSkill,
  travelSkill,
} from '../../src/skills/survival.js';
import type { Observation, SkillContext } from '../../src/core/types.js';

function makeSurvivalCtx(opts: {
  timeOfDay?: number;
  inventory?: Array<{ name: string; type: number; count: number; foodPoints?: number }>;
  blocks?: Array<{ x: number; y: number; z: number; name: string }>;
  chestItems?: Array<{ name: string; type: number; count: number }>;
  smeltOutput?: { name: string; type: number; count: number } | null;
} = {}) {
  const inventory = [...(opts.inventory ?? [])];
  const world = new Map<string, string>();
  for (const b of opts.blocks ?? []) {
    world.set(`${b.x},${b.y},${b.z}`, b.name);
  }
  const chestContents = [...(opts.chestItems ?? [])];
  let chestClosed = false;
  let furnaceClosed = false;
  let sleptIn: string | null = null;
  let lookedAtHost = false;

  const removeInv = (type: number, count: number) => {
    const stack = inventory.find((i) => i.type === type);
    if (!stack) throw new Error('missing item');
    stack.count -= count;
    if (stack.count <= 0) {
      const idx = inventory.indexOf(stack);
      if (idx >= 0) inventory.splice(idx, 1);
    }
  };
  const addInv = (name: string, type: number, count: number) => {
    const stack = inventory.find((i) => i.name === name);
    if (stack) stack.count += count;
    else inventory.push({ name, type, count });
  };

  const bot: any = {
    username: 'Companion',
    entity: { id: 1, position: new Vec3(0, 64, 0) },
    time: { timeOfDay: opts.timeOfDay ?? 6000 },
    registry: { foodsByName: { cooked_beef: { foodPoints: 8 }, bread: { foodPoints: 5 } } },
    players: {
      Owner: { username: 'Owner', entity: { id: 2, position: new Vec3(2, 64, 0) } },
    },
    inventory: {
      items: () => inventory.map((i) => ({ ...i })),
    },
    blockAt(pos: Vec3) {
      if (!(pos instanceof Vec3)) throw new TypeError('blockAt requires Vec3');
      const key = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
      return {
        name: world.get(key) ?? 'air',
        position: new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)),
      };
    },
    async equip() {},
    async placeBlock(refBlock: any, face: Vec3) {
      const target = refBlock.position.plus(face);
      world.set(`${target.x},${target.y},${target.z}`, 'torch');
      const torch = inventory.find((i) => i.name === 'torch');
      if (torch) removeInv(torch.type, 1);
    },
    async sleep(bedBlock: any) {
      sleptIn = bedBlock.name;
    },
    async lookAt() {
      lookedAtHost = true;
    },
    async toss(type: number, _meta: unknown, count: number) {
      removeInv(type, count);
    },
    async openContainer() {
      return {
        containerItems: () => chestContents.map((i) => ({ ...i })),
        async deposit(type: number, _meta: unknown, count: number) {
          const src = inventory.find((i) => i.type === type);
          if (!src) throw new Error('missing deposit item');
          const name = src.name;
          removeInv(type, count);
          const existing = chestContents.find((i) => i.name === name);
          if (existing) existing.count += count;
          else chestContents.push({ name, type, count });
        },
        async withdraw(type: number, _meta: unknown, count: number) {
          const src = chestContents.find((i) => i.type === type);
          if (!src) throw new Error('missing chest item');
          const name = src.name;
          src.count -= count;
          if (src.count <= 0) {
            const idx = chestContents.indexOf(src);
            if (idx >= 0) chestContents.splice(idx, 1);
          }
          addInv(name, type, count);
        },
        close() {
          chestClosed = true;
        },
      };
    },
    async openFurnace() {
      let currentOutput: { name: string; type: number; count: number } | null = null;
      let loadedInput = 0;
      return {
        async putFuel(type: number, _meta: unknown, count: number) {
          removeInv(type, count);
        },
        async putInput(type: number, _meta: unknown, count: number) {
          removeInv(type, count);
          loadedInput = count;
          if (opts.smeltOutput) {
            currentOutput = { ...opts.smeltOutput, count: Math.min(count, opts.smeltOutput.count) };
          }
        },
        inputItem: () => (loadedInput > 0 ? { count: 0 } : null),
        outputItem: () => currentOutput,
        async takeOutput() {
          if (!currentOutput) return;
          addInv(currentOutput.name, currentOutput.type, currentOutput.count);
          currentOutput = null;
        },
        close() {
          furnaceClosed = true;
        },
      };
    },
  };

  const obs = (): Observation => ({
    ts: Date.now(),
    sessionId: 's-1',
    bot: {
      username: 'Companion',
      position: { x: 0, y: 64, z: 0 },
      health: 20,
      food: 20,
      oxygen: 20,
      inWater: false,
      onFire: false,
      dimension: 'overworld',
    },
    inventory: inventory.map((i) => ({ name: i.name, count: i.count })),
    equipment: { hand: null, 'off-hand': null, head: null, torso: null, legs: null, feet: null },
    entities: [],
    currentTask: null,
    chat: [],
    host: { username: 'Owner', present: true, position: { x: 2, y: 64, z: 0 }, distance: 2 },
  });

  const ctx: SkillContext = {
    bot,
    hostPlayer: 'Owner',
    shared: new Map(),
    observation: obs,
    log: () => {},
  };

  return {
    ctx,
    inventory,
    chestContents,
    wasChestClosed: () => chestClosed,
    wasFurnaceClosed: () => furnaceClosed,
    getSleptIn: () => sleptIn,
    didLookAtHost: () => lookedAtHost,
  };
}

test('place_torch places a torch on solid floor and decreases inventory', async () => {
  const h = makeSurvivalCtx({
    inventory: [{ name: 'torch', type: 50, count: 4 }],
    blocks: [{ x: 0, y: 63, z: 0, name: 'stone' }],
  });
  assert.equal(placeTorchSkill.preconditions(h.ctx, {}).ok, true);
  const res = await placeTorchSkill.run(h.ctx, {}, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(res.effectState, 'known');
  assert.equal(h.inventory[0]?.count, 3);
});

test('sleep refuses during daytime and sleeps in nearby bed at night', async () => {
  const day = makeSurvivalCtx({
    timeOfDay: 6000,
    blocks: [{ x: 1, y: 64, z: 0, name: 'red_bed' }],
  });
  const preDay = sleepSkill.preconditions(day.ctx, {});
  assert.equal(preDay.ok, false);
  assert.match(preDay.reasons[0] ?? '', /daytime/);

  const night = makeSurvivalCtx({
    timeOfDay: 13500,
    blocks: [{ x: 1, y: 64, z: 0, name: 'red_bed' }],
  });
  assert.equal(sleepSkill.preconditions(night.ctx, {}).ok, true);
  const res = await sleepSkill.run(night.ctx, {}, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(night.getSleptIn(), 'red_bed');
});

test('chest supports inspect, deposit and withdraw with fresh snapshot and guaranteed close', async () => {
  const h = makeSurvivalCtx({
    inventory: [{ name: 'cobblestone', type: 4, count: 16 }],
    blocks: [{ x: 1, y: 64, z: 0, name: 'chest' }],
    chestItems: [{ name: 'oak_log', type: 17, count: 10 }],
  });

  const inspect = await chestSkill.run(h.ctx, { action: 'inspect' }, new AbortController().signal);
  assert.equal(inspect.ok, true);
  assert.deepEqual(inspect.data?.snapshot, [{ name: 'oak_log', count: 10 }]);
  assert.equal(h.wasChestClosed(), true);

  const dep = await chestSkill.run(
    h.ctx,
    { action: 'deposit', item: 'cobblestone', count: 6 },
    new AbortController().signal,
  );
  assert.equal(dep.ok, true);
  assert.equal(dep.metrics?.moved, 6);
  assert.equal(h.inventory.find((i) => i.name === 'cobblestone')?.count, 10);

  const wd = await chestSkill.run(
    h.ctx,
    { action: 'withdraw', item: 'oak_log', count: 4 },
    new AbortController().signal,
  );
  assert.equal(wd.ok, true);
  assert.equal(wd.metrics?.moved, 4);
  assert.equal(h.inventory.find((i) => i.name === 'oak_log')?.count, 4);
});

test('smelt refuses without fuel and succeeds when furnace, fuel and input are present', async () => {
  const noFuel = makeSurvivalCtx({
    inventory: [{ name: 'raw_iron', type: 700, count: 3 }],
    blocks: [{ x: 1, y: 64, z: 0, name: 'furnace' }],
  });
  const preNoFuel = smeltSkill.preconditions(noFuel.ctx, { input: 'raw_iron', count: 2 });
  assert.equal(preNoFuel.ok, false);
  assert.match(preNoFuel.reasons[0] ?? '', /fuel/);

  const okCase = makeSurvivalCtx({
    inventory: [
      { name: 'raw_iron', type: 700, count: 3 },
      { name: 'coal', type: 263, count: 4 },
    ],
    blocks: [{ x: 1, y: 64, z: 0, name: 'furnace' }],
    smeltOutput: { name: 'iron_ingot', type: 265, count: 2 },
  });
  assert.equal(smeltSkill.preconditions(okCase.ctx, { input: 'raw_iron', count: 2 }).ok, true);
  const res = await smeltSkill.run(
    okCase.ctx,
    { input: 'raw_iron', count: 2, waitMs: 1000 },
    new AbortController().signal,
  );
  assert.equal(res.ok, true);
  assert.equal(res.data?.output, 'iron_ingot');
  assert.equal(okCase.inventory.find((i) => i.name === 'iron_ingot')?.count, 2);
  assert.equal(okCase.wasFurnaceClosed(), true);
});

test('share_supply faces host and tosses food supply keeping reserve', async () => {
  const h = makeSurvivalCtx({
    inventory: [{ name: 'cooked_beef', type: 364, count: 6, foodPoints: 8 }],
  });
  assert.equal(shareSupplySkill.preconditions(h.ctx, { category: 'food', count: 2 }).ok, true);
  const res = await shareSupplySkill.run(h.ctx, { category: 'food', count: 2 }, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(h.didLookAtHost(), true);
  assert.equal(res.data?.item, 'cooked_beef');
  assert.equal(res.data?.count, 2);
  assert.equal(h.inventory.find((i) => i.name === 'cooked_beef')?.count, 4);
});

test('travel validates distance cap and confirms arrival at destination', async () => {
  const h = makeSurvivalCtx();
  const tooFar = travelSkill.preconditions(h.ctx, { x: 1000, y: 64, z: 0 });
  assert.equal(tooFar.ok, false);
  assert.match(tooFar.reasons[0] ?? '', /too far/);

  assert.equal(travelSkill.preconditions(h.ctx, { x: 1, y: 64, z: 1, label: 'home' }).ok, true);
  const res = await travelSkill.run(
    h.ctx,
    { x: 1, y: 64, z: 1, range: 2, label: 'home' },
    new AbortController().signal,
  );
  assert.equal(res.ok, true);
  assert.equal(res.data?.label, 'home');
  assert.equal(res.effectState, 'known');
});

test('place_torch with skipIfLit skips outdoors under open sky even at night', async () => {
  const h = makeSurvivalCtx({
    inventory: [{ name: 'torch', type: 50, count: 4 }],
  });
  const anyBot: any = h.ctx.bot;
  anyBot.time = { timeOfDay: 21000 };
  const origBlockAt = anyBot.blockAt.bind(anyBot);
  anyBot.blockAt = (pos: any) => {
    const blk = origBlockAt(pos);
    return blk ? { ...blk, light: 3, skyLight: 15 } : { name: 'air', light: 3, skyLight: 15 };
  };
  const res = await placeTorchSkill.run(h.ctx, { skipIfLit: true }, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(res.data?.skipped, true);
  assert.equal(res.data?.reason, 'outdoors_skip');
});

test('sleep with setSpawnOnly=true activates nearby bed during daytime to set respawn point', async () => {
  const h = makeSurvivalCtx({
    timeOfDay: 6000,
    blocks: [{ x: 1, y: 64, z: 0, name: 'white_bed' }],
  });
  let activatedBed: string | null = null;
  (h.ctx.bot as any).activateBlock = async (blk: any) => {
    activatedBed = blk.name;
  };
  assert.equal(sleepSkill.preconditions(h.ctx, { setSpawnOnly: true }).ok, true);
  const res = await sleepSkill.run(h.ctx, { setSpawnOnly: true }, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(res.data?.action, 'set_spawn');
  assert.equal(activatedBed, 'white_bed');
});

test('smelt with action=collect retrieves pre-smelted furnace output without input or fuel', async () => {
  const h = makeSurvivalCtx({
    inventory: [],
    blocks: [{ x: 1, y: 64, z: 0, name: 'furnace' }],
  });
  let furnaceClosed = false;
  let readyOutput: { name: string; type: number; count: number } | null = {
    name: 'iron_ingot',
    type: 265,
    count: 6,
  };
  (h.ctx.bot as any).openFurnace = async () => ({
    inputItem: () => null,
    outputItem: () => readyOutput,
    async takeOutput() {
      if (!readyOutput) return;
      h.inventory.push({ ...readyOutput });
      readyOutput = null;
    },
    close() {
      furnaceClosed = true;
    },
  });
  assert.equal(smeltSkill.preconditions(h.ctx, { action: 'collect' }).ok, true);
  const res = await smeltSkill.run(h.ctx, { action: 'collect' }, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(res.data?.action, 'collect');
  assert.equal(res.data?.output, 'iron_ingot');
  assert.equal(res.data?.produced, 6);
  assert.equal(h.inventory.find((i) => i.name === 'iron_ingot')?.count, 6);
  assert.equal(furnaceClosed, true);
});

test('chest withdraw with item=auto takes missing survival gear, food, and materials', async () => {
  const h = makeSurvivalCtx({
    inventory: [],
    blocks: [{ x: 1, y: 64, z: 0, name: 'chest' }],
    chestItems: [
      { name: 'iron_sword', type: 267, count: 1 },
      { name: 'wooden_sword', type: 268, count: 1 },
      { name: 'stone_pickaxe', type: 274, count: 1 },
      { name: 'cooked_beef', type: 364, count: 12 },
      { name: 'iron_ingot', type: 265, count: 20 },
    ],
  });
  assert.equal(chestSkill.preconditions(h.ctx, { action: 'withdraw', item: 'auto' }).ok, true);
  const res = await chestSkill.run(h.ctx, { action: 'withdraw', item: 'auto' }, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(res.data?.item, 'auto');
  assert.equal(h.inventory.find((i) => i.name === 'iron_sword')?.count, 1);
  assert.equal(h.inventory.find((i) => i.name === 'wooden_sword'), undefined, 'must not take inferior wooden_sword when iron_sword is present');
  assert.equal(h.inventory.find((i) => i.name === 'stone_pickaxe')?.count, 1);
  assert.equal(h.inventory.find((i) => i.name === 'cooked_beef')?.count, 8);
  assert.equal(h.inventory.find((i) => i.name === 'iron_ingot')?.count, 8);
  assert.equal(h.wasChestClosed(), true);
});

test('sleep skips occupied bed and sleeps in second unoccupied bed, or reports all_beds_occupied', async () => {
  // 1. Bed #1 is occupied (block property + runtime error), bed #2 is free -> sleeps in bed #2
  const h = makeSurvivalCtx({
    timeOfDay: 14000,
    blocks: [
      { x: 1, y: 64, z: 0, name: 'white_bed' },
      { x: 3, y: 64, z: 0, name: 'red_bed' },
    ],
  });
  const anyBot: any = h.ctx.bot;
  const origBlockAt = anyBot.blockAt.bind(anyBot);
  anyBot.blockAt = (pos: Vec3) => {
    const blk = origBlockAt(pos);
    if (blk.name === 'white_bed') {
      return { ...blk, getProperties: () => ({ occupied: true }) };
    }
    if (blk.name === 'red_bed') {
      return { ...blk, getProperties: () => ({ occupied: false }) };
    }
    return blk;
  };
  let sleptBlock: any = null;
  anyBot.sleep = async (blk: any) => {
    if (blk.name === 'white_bed') throw new Error('the bed is occupied');
    sleptBlock = blk;
  };

  assert.equal(sleepSkill.preconditions(h.ctx, {}).ok, true);
  const res = await sleepSkill.run(h.ctx, {}, new AbortController().signal);
  assert.equal(res.ok, true);
  assert.equal(sleptBlock?.name, 'red_bed');
  assert.deepEqual(res.data?.position, { x: 3, y: 64, z: 0 });

  // 2. When all nearby beds are occupied -> preconditions fail with all_beds_occupied
  const hAll = makeSurvivalCtx({
    timeOfDay: 14000,
    blocks: [{ x: 1, y: 64, z: 0, name: 'white_bed' }],
  });
  const anyBotAll: any = hAll.ctx.bot;
  const origAllBlockAt = anyBotAll.blockAt.bind(anyBotAll);
  anyBotAll.blockAt = (pos: Vec3) => {
    const blk = origAllBlockAt(pos);
    if (blk.name === 'white_bed') {
      return { ...blk, getProperties: () => ({ occupied: true }) };
    }
    return blk;
  };
  const preAll = sleepSkill.preconditions(hAll.ctx, {});
  assert.equal(preAll.ok, false);
  assert.equal(preAll.reasons.includes('all_beds_occupied'), true);
});

test('smelt with action=start loads fuel and input and returns immediately with furnace position and ETA', async () => {
  const h = makeSurvivalCtx({
    inventory: [
      { name: 'chicken', type: 365, count: 4 },
      { name: 'coal', type: 263, count: 8 },
    ],
    blocks: [{ x: 2, y: 64, z: -1, name: 'furnace' }],
  });
  let fuelLoaded = 0;
  let inputLoaded = 0;
  let closed = false;
  (h.ctx.bot as any).openFurnace = async () => ({
    async putFuel(_t: number, _m: unknown, count: number) {
      fuelLoaded = count;
    },
    async putInput(_t: number, _m: unknown, count: number) {
      inputLoaded = count;
    },
    close() {
      closed = true;
    },
  });

  assert.equal(smeltSkill.preconditions(h.ctx, { action: 'start', input: 'chicken', count: 3 }).ok, true);
  const res = await smeltSkill.run(
    h.ctx,
    { action: 'start', input: 'chicken', count: 3, fuel: 'coal' },
    new AbortController().signal,
  );
  assert.equal(res.ok, true);
  assert.equal(res.data?.action, 'started');
  assert.equal(res.data?.input, 'chicken');
  assert.equal(res.data?.count, 3);
  assert.equal(res.data?.estimatedReadySec, 30);
  assert.deepEqual(res.data?.position, { x: 2, y: 64, z: -1 });
  assert.equal(fuelLoaded, 2);
  assert.equal(inputLoaded, 3);
  assert.equal(closed, true);
});

test('chest withdraw succeeds via chest delta even when MC 1.21.6 inventory lags behind open container window', async () => {
  const h = makeSurvivalCtx({
    inventory: [{ name: 'iron_ingot', type: 265, count: 6 }],
    blocks: [{ x: 1, y: 64, z: 0, name: 'chest' }],
  });
  let chestIron = 31;
  let closed = false;
  (h.ctx.bot as any).openContainer = async () => ({
    containerItems: () => (chestIron > 0 ? [{ name: 'iron_ingot', type: 265, count: chestIron }] : []),
    async withdraw(_type: number, _meta: unknown, count: number) {
      // Simulate MC 1.21.6: chest loses the stack immediately, while bot.inventory
      // does not reflect the addition until after container.close().
      chestIron -= count;
    },
    close() {
      closed = true;
      const stack = h.inventory.find((i) => i.name === 'iron_ingot');
      if (stack) stack.count += 1;
    },
  });

  const res = await chestSkill.run(
    h.ctx,
    { action: 'withdraw', item: 'iron_ingot', count: 1, maxDistance: 8 },
    new AbortController().signal,
  );
  assert.equal(res.ok, true);
  assert.equal(res.data?.moved, 1);
  assert.equal(closed, true);
  assert.equal(h.inventory.find((i) => i.name === 'iron_ingot')?.count, 7);
});
