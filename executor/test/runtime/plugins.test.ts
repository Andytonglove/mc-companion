import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { loadPlugins, type PluginModules } from '../../src/plugins.js';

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
