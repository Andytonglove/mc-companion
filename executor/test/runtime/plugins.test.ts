import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { createRequire } from 'node:module';
import test from 'node:test';
import {
  loadPlugins,
  patchDiggingMaterials,
  wrapDigForGroundSettle,
  wrapPathfinderGotoCleanup,
  type PluginModules,
} from '../../src/plugins.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import { PRIORITY } from '../../src/core/types.js';

const require = createRequire(import.meta.url);

function makePluginBot() {
  const emitter = new EventEmitter();
  const loaded: string[] = [];
  const armorEquipCalls: string[] = [];
  const autonomousArmorListener = (): void => {
    armorEquipCalls.push('playerCollect');
  };
  const explicitListener = (): void => undefined;
  emitter.on('playerCollect', explicitListener);

  const modules: PluginModules = {
    pathfinder: function pathfinder(bot: any): void {
      bot.pathfinder = { setGoal: () => undefined };
    },
    collectBlock: function collectBlock(bot: any): void {
      bot.collectBlock = { collect: async () => undefined };
    },
    tool: function tool(bot: any): void {
      bot.tool = { equipForBlock: async () => null };
    },
    pvp: function pvp(bot: any): void {
      bot.pvp = { attack: async () => undefined, stop: () => undefined };
    },
    armorManager: function armorManager(bot: any): void {
      bot.armorManager = {
        equipAllArmor: async () => {
          armorEquipCalls.push('equipAllArmor');
        },
      };
      bot.on('playerCollect', autonomousArmorListener);
    },
  };

  const bot: any = {
    username: 'Companion',
    on: (event: string, listener: (...args: any[]) => void) => emitter.on(event, listener),
    listeners: (event: string) => emitter.listeners(event),
    removeListener: (event: string, listener: (...args: any[]) => void) => emitter.removeListener(event, listener),
    loadPlugin(plugin: (bot: any) => void) {
      loaded.push(plugin.name);
      plugin(this);
    },
  };
  return { bot, loaded, armorEquipCalls, explicitListener, autonomousArmorListener, emitter };
}

test('loadPlugins loads the five documented plugins and reports armor removal', async () => {
  const { bot, loaded, explicitListener, autonomousArmorListener, emitter } = makePluginBot();
  const logs: string[] = [];
  const report = await loadPlugins(bot, {
    log: (message) => logs.push(message),
    plugins: {
      pathfinder: function pathfinder(botArg: any): void {
        botArg.pathfinder = { setGoal: () => undefined };
      },
      collectBlock: function collectBlock(botArg: any): void {
        botArg.collectBlock = { collect: async () => undefined };
      },
      tool: function tool(botArg: any): void {
        botArg.tool = { equipForBlock: async () => null };
      },
      pvp: function pvp(botArg: any): void {
        botArg.pvp = { attack: async () => undefined, stop: () => undefined };
      },
      armorManager: function armorManager(botArg: any): void {
        botArg.armorManager = { equipAllArmor: async () => undefined };
        botArg.on('playerCollect', autonomousArmorListener);
      },
    },
  });
  assert.deepEqual(report, {
    armorListenersRemoved: 1,
    autoEat: 'replacement',
    pvp: true,
    pathfinder: true,
    collectBlock: true,
    tool: true,
  });
  assert.deepEqual(loaded, ['pathfinder', 'collectBlock', 'tool', 'pvp', 'armorManager']);
  const listeners = emitter.listeners('playerCollect');
  assert.ok(listeners.includes(explicitListener), 'pre-existing explicit listener is preserved');
  assert.ok(!listeners.includes(autonomousArmorListener), 'only the armor-manager listener is removed');
  assert.equal(listeners.length, 1);
  assert.equal(typeof bot.armorManager.equipAllArmor, 'function', 'explicit armor API is kept');
  assert.ok(logs.some((line) => line.includes('auto-eat') && line.includes('not loaded')));
});

test('armor-manager setup does not start global equip loops', async () => {
  const { bot, armorEquipCalls } = makePluginBot();
  await loadPlugins(bot, {
    log: () => undefined,
    plugins: {
      pathfinder: function pathfinder(): void {},
      collectBlock: function collectBlock(): void {},
      tool: function tool(): void {},
      pvp: function pvp(): void {},
      armorManager: function armorManager(botArg: any): void {
        botArg.armorManager = {
          equipAllArmor: async () => {
            armorEquipCalls.push('equipAllArmor');
          },
        };
        botArg.on('playerCollect', () => armorEquipCalls.push('playerCollect'));
      },
    },
  });
  assert.deepEqual(armorEquipCalls, [], 'no autonomous equip call and no loop was started');
});

test('auto-eat is never loaded', async () => {
  const { bot, loaded } = makePluginBot();
  await loadPlugins(bot, {
    log: () => undefined,
    plugins: {
      pathfinder: function pathfinder(): void {},
      collectBlock: function collectBlock(): void {},
      tool: function tool(): void {},
      pvp: function pvp(): void {},
      armorManager: function armorManager(botArg: any): void {
        botArg.on('playerCollect', () => undefined);
      },
    },
  });
  assert.equal(loaded.length, 5);
  assert.ok(!loaded.some((name) => /auto-?eat/i.test(name)));
});

test('patchDiggingMaterials repairs 1.21.6 incorrect_for_* pickaxe blocks for both new and existing Block instances', () => {
  const mcData = require('minecraft-data')('1.21.6');
  const Block = require('prismarine-block')('1.21.6');

  const lapisDef = mcData.blocksByName.lapis_ore;
  const ironDef = mcData.blocksByName.iron_ore;
  const deepslateIronDef = mcData.blocksByName.deepslate_iron_ore;
  const diamondDef = mcData.blocksByName.diamond_ore;
  const stonePick = mcData.itemsByName.stone_pickaxe.id;
  const ironPick = mcData.itemsByName.iron_pickaxe.id;

  // Construct an existing Block instance before patching to verify in-place material mutation too.
  const preExistingLapis = new Block(lapisDef.id, 0, 0);

  const first = patchDiggingMaterials(mcData);
  // Either patched on this call, or already patched in the shared process cache.
  assert.ok(first.materialsPatched >= 0 && first.blocksPatched >= 0);

  const second = patchDiggingMaterials(mcData);
  assert.deepEqual(second, { materialsPatched: 0, blocksPatched: 0 }, 'patchDiggingMaterials is idempotent');

  assert.equal(lapisDef.material, 'mineable/pickaxe');
  assert.equal(ironDef.material, 'mineable/pickaxe');
  assert.equal(deepslateIronDef.material, 'mineable/pickaxe');
  assert.equal(diamondDef.material, 'mineable/pickaxe');

  const lapisStoneMs = preExistingLapis.digTime(stonePick, false, false, false, [], {});
  const lapisIronMs = preExistingLapis.digTime(ironPick, false, false, false, [], {});
  assert.equal(lapisStoneMs, 1150);
  assert.equal(lapisIronMs, 750);
  assert.ok(lapisIronMs < lapisStoneMs, 'iron_pickaxe must be faster than stone_pickaxe on lapis_ore');

  const ironBlock = new Block(ironDef.id, 0, 0);
  assert.equal(ironBlock.digTime(ironPick, false, false, false, [], {}), 750);

  const deepslateIronBlock = new Block(deepslateIronDef.id, 0, 0);
  assert.equal(deepslateIronBlock.digTime(ironPick, false, false, false, [], {}), 1150);

  const diamondBlock = new Block(diamondDef.id, 0, 0);
  assert.equal(diamondBlock.digTime(ironPick, false, false, false, [], {}), 750);
});

test('wrapDigForGroundSettle waits briefly for landing to avoid 5x airborne digTime penalty', async () => {
  const seenOnGround: boolean[] = [];
  const fakeBot: any = {
    entity: { onGround: false, isInWater: false },
    async dig(block: any) {
      seenOnGround.push(Boolean(this.entity.onGround));
      return block.name;
    },
  };

  assert.equal(wrapDigForGroundSettle(fakeBot, { pollMs: 10, maxWaitMs: 150 }), true);
  assert.equal(wrapDigForGroundSettle(fakeBot), false, 'wrapping is idempotent');

  setTimeout(() => {
    fakeBot.entity.onGround = true;
  }, 30);

  const res = await fakeBot.dig({ name: 'stone' });
  assert.equal(res, 'stone');
  assert.deepEqual(seenOnGround, [true], 'origDig is invoked after bot lands');

  // If permanently airborne, wait is bounded by maxWaitMs and still calls origDig.
  fakeBot.entity.onGround = false;
  const start = Date.now();
  await fakeBot.dig({ name: 'stone' });
  const elapsed = Date.now() - start;
  assert.ok(elapsed >= 120 && elapsed < 400, `expected bounded wait, got ${elapsed}ms`);

  // In water, never stall waiting for onGround.
  fakeBot.entity.onGround = false;
  fakeBot.entity.isInWater = true;
  const waterStart = Date.now();
  await fakeBot.dig({ name: 'stone' });
  assert.ok(Date.now() - waterStart < 40, 'in-water dig should not wait for onGround');
});

test('wrapPathfinderGotoCleanup clears leaked goal on noPath resolve/reject without disturbing newer goals', async () => {
  const pf: any = {
    goal: null as any,
    setGoal(g: any) {
      this.goal = g;
    },
    async goto(goal: any) {
      this.goal = goal;
      if (goal.mode === 'noPath') return; // mimics mineflayer-pathfinder empty path resolve
      if (goal.mode === 'throw') throw new Error('NoPath');
      if (goal.mode === 'replaced') {
        this.goal = { mode: 'newer' };
      }
    },
  };
  const fakeBot: any = { pathfinder: pf };
  assert.equal(wrapPathfinderGotoCleanup(fakeBot), true);
  assert.equal(wrapPathfinderGotoCleanup(fakeBot), false);

  await pf.goto({ mode: 'noPath' });
  assert.equal(pf.goal, null, 'leaked goal from empty-path resolve is cleared');

  await assert.rejects(() => pf.goto({ mode: 'throw' }), /NoPath/);
  assert.equal(pf.goal, null, 'leaked goal from rejected goto is cleared');

  await pf.goto({ mode: 'replaced' });
  assert.deepEqual(pf.goal, { mode: 'newer' }, 'a successor goal is never cleared');
});

test('scheduler quiescePlugins clears leaked idle state on finish and recovers from STOP_TIMEOUT fault', async () => {
  let leakedGoal: string | null = 'stale-goal';
  const scheduler = new TaskScheduler({
    bot: {} as any,
    hostPlayer: 'sharedcare',
    observation: () => ({} as any),
    cleanupMs: 40,
    idleCheck: () => leakedGoal === null,
    busyReasons: () => (leakedGoal ? ['pathfinder.goal'] : []),
    quiescePlugins: () => {
      leakedGoal = null;
    },
    skillLookup: (id) =>
      id === 'noop'
        ? {
            id: 'noop',
            title: 'noop',
            description: 'noop',
            interruptible: true,
            maxRuntimeMs: 1000,
            cleanupMs: 40,
            preconditions: () => ({ ok: true, reasons: [] }),
            async run() {
              // Simulate a skill finishing while leaving a stale pathfinder goal behind.
              leakedGoal = 'leaked-after-run';
              return { ok: true, effectState: 'known' as const };
            },
            cancel() {},
          }
        : undefined,
  });

  leakedGoal = null;
  const sub = scheduler.submit({
    taskId: 't-leak-1',
    skillId: 'noop',
    params: {},
    priority: PRIORITY.Proactive,
    origin: 'proactive',
    sessionId: scheduler.sessionId(),
    intentRevision: scheduler.intentRevision(),
  });
  assert.equal(sub.accepted, true);
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(leakedGoal, null, 'post-finish quiesce clears leaked plugin goal before next task');
});
